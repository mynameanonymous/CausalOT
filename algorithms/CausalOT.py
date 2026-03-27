import torch.nn as nn
from models.loss import SinkhornDistance
from pytorch_metric_learning import losses
from models.models import ResClassifier_MME, classifier
from sklearn import svm
import torch
import torch.nn.functional as F
import numpy as np
import ot  # Python Optimal Transport library
from statsmodels.tsa.stattools import grangercausalitytests
# balah blah
import torch
import numpy as np
from sklearn.decomposition import PCA


class Algorithm(torch.nn.Module):
    """
    A subclass of Algorithm implements a domain adaptation algorithm.
    Subclasses should implement the update() method.
    """

    def __init__(self, configs):
        super(Algorithm, self).__init__()
        self.configs = configs
        self.cross_entropy = nn.CrossEntropyLoss()
        
    def update(self, *args, **kwargs):
        raise NotImplementedError

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, fl=128):
        super(SpectralConv1d, self).__init__()

        """
        1D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  #Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels*out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))
        self.pi = torch.acos(torch.zeros(1)).item() * 2
        
    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x = torch.cos(x)
        x_ft = torch.fft.rfft(x,norm='ortho')
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1,  device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1) 
        r = out_ft[:, :, :self.modes1].abs()
        p = out_ft[:, :, :self.modes1].angle() 
        return torch.concat([r,p],-1), out_ft


class CNN(nn.Module):
    def __init__(self, configs):
        super(CNN, self).__init__()
        self.width = configs.input_channels
        self.channel = configs.input_channels
        self.fl =   configs.sequence_len
        self.fc0 = nn.Linear(self.channel, self.width) # input channel is 2: (a(x), x)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(configs.input_channels, configs.mid_channels, kernel_size=configs.kernel_size,
                      stride=configs.stride, bias=False, padding=(configs.kernel_size // 2)),
            nn.BatchNorm1d(configs.mid_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(configs.dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(configs.mid_channels, configs.mid_channels , kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(configs.mid_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(configs.mid_channels , configs.final_out_channels, kernel_size=8, stride=1, bias=False,
                      padding=4),
            nn.BatchNorm1d(configs.final_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool1d(configs.features_len)

        
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block3(x)
        x = self.adaptive_pool(x)
        x_flat = x.reshape(x.shape[0], -1)
        return x_flat

class tf_encoder(nn.Module):
    def __init__(self, configs):
        super(tf_encoder, self).__init__()
        self.modes1 = configs.fourier_modes   # Number of low-frequency modes to keep
        self.width = configs.input_channels
        self.length =  configs.sequence_len
        self.freq_feature = SpectralConv1d(self.width, self.width, self.modes1,self.length)  # Frequency Feature Encoder
        self.bn_freq = nn.BatchNorm1d(configs.fourier_modes*2)   # It doubles because frequency features contain both amplitude and phase
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cnn = CNN(configs).to(self.device)  # Time Feature Encoder
        self.avg = nn.Conv1d(self.width, 1, kernel_size=3 ,
                  stride=configs.stride, bias=False, padding=(3 // 2))   


    def forward(self, x):
        ef, out_ft = self.freq_feature(x)
        ef = F.relu(self.bn_freq(self.avg(ef).squeeze()))
        et = self.cnn(x)
        f = torch.concat([ef,et],-1)
        return F.normalize(f), out_ft

class tf_decoder(nn.Module):
    def __init__(self, configs):
        super(tf_decoder, self).__init__()
        self.input_channels, self.sequence_len = configs.input_channels, configs.sequence_len
        self.bn1 = nn.BatchNorm1d(self.input_channels,self.sequence_len)
        self.bn2 = nn.BatchNorm1d(self.input_channels,self.sequence_len)
        self.convT = torch.nn.ConvTranspose1d(configs.final_out_channels, self.sequence_len, self.input_channels, stride=1)
        self.modes = configs.fourier_modes

    def forward(self, f, out_ft):
        x_low = self.bn1(torch.fft.irfft(out_ft, n=128))   # reconstruct  time series by using low frequency frequency features
        et = f[:,self.modes*2:]
        x_high = F.relu(self.bn2(self.convT(et.unsqueeze(2)).permute(0,2,1))) # reconstruct time series by using time features for high frequency patterns. 
        return x_low + x_high


class CausalOT(Algorithm):
    def __init__(self, configs, hparams, device):
        super(CausalOT, self).__init__(configs)
        self.feature_extractor = tf_encoder(configs).to(device)
        self.decoder = tf_decoder(configs).to(device)
        self.classifier = classifier(configs).to(device)
        
        self.optimizer = torch.optim.Adam(
            list(self.feature_extractor.parameters()) + \
                list(self.decoder.parameters())+\
                list(self.classifier.parameters()),
            lr=hparams["learning_rate"],
            weight_decay=hparams["weight_decay"]
        )
        self.coptimizer = torch.optim.Adam(
            list(self.feature_extractor.parameters())+list(self.decoder.parameters()),
            lr=1*hparams["learning_rate"],
            weight_decay=hparams["weight_decay"]
        )
            
        self.hparams = hparams
        self.recons = nn.L1Loss(reduction='sum').to(device)
        self.pi = torch.acos(torch.zeros(1)).item() * 2
        self.loss_func = losses.ContrastiveLoss(pos_margin=1)
        self.sink = SinkhornDistance(eps=1e-3, max_iter=1000, reduction='sum')



    # util functions for the causal OT setup
    # NOTE : below granger graph is use with the adb fuller test for stationarity check for traning remove that part or just refere to previous version
    def compute_granger_graph(
        self,
        X,
        max_lag=4,
        threshold=0.90,
        eps=1e-8,
        pca_dim=128,
        pca_threshold_dim=1024,
        pval_threshold=0.05,       # keep edge only if p-value < this
        max_diff=2,                # max number of differences to try for stationarity
    ):
        """
        Compute Granger causality adjacency matrix (binary) with:
        - ADF stationarity check + differencing until stationary (up to max_diff)
        - VAR lag order selected by BIC (over range 1..p_max)
        - Pairwise Granger tests at chosen lag; retain edge i->j if p-value < pval_threshold

        Input:
            X: torch tensor shaped (B, D, T) or (B, T, D). This function assumes input is (B, D, T),
            like in your pipeline prior to permuting — so we permute to (B, T, D).
        Returns:
            G: torch.Tensor shape (d_out, d_out) on same device as X
        """
        if X.dim() != 3:
            raise ValueError("X must be 3D tensor (B, D, T) or (B, T, D)")

        if X.shape[1] == X.shape[-1]:
            X = X.permute(0, 2, 1).contiguous()

        B, T, D = X.shape
        device = X.device

        if T <= 4:
            p_max = 1
        else:
            p_max = max(1, int(np.sqrt(T)))
        p_max = min(p_max, 10)

        X_flat = X.detach().cpu().numpy().reshape(B * T, D)  # shape (B*T, D)

        mean = X_flat.mean(axis=0, keepdims=True)
        std = X_flat.std(axis=0, keepdims=True) + eps
        X_std = (X_flat - mean) / std

        pca_model = None
        if D > pca_threshold_dim:
            print(f"[INFO] Applying PCA: D={D} -> {pca_dim}")
            pca_model = PCA(n_components=min(pca_dim, D))
            X_use = pca_model.fit_transform(X_std)  # shape (B*T, d_out)
        else:
            X_use = X_std
        d_out = X_use.shape[1]

        n_obs = X_use.shape[0]
        if n_obs <= p_max + 1:
            print(f"[WARN] Not enough observations (n_obs={n_obs}) for p_max={p_max}. Returning zero graph.")
            return torch.zeros(d_out, d_out, device=device), pca_model, 0

        X_stationary = X_use.copy()
        max_d = 0

        for col in range(d_out):
            series = X_stationary[:, col]
            d = 0
            try:
                pval = adfuller(series, autolag='AIC')[1]
            except Exception as e:
                pval = 0.0

            while pval > 0.05 and d < max_diff:
                series = np.diff(series, n=1)
                d += 1
                if len(series) < (p_max + 2):
                    break
                try:
                    pval = adfuller(series, autolag='AIC')[1]
                except Exception:
                    break
            if d > max_d:
                max_d = d

        if max_d > 0:
            for _ in range(max_d):
                X_stationary = np.diff(X_stationary, axis=0)
            print(f"[INFO] Differenced all series by max_d = {max_d}. New n_obs = {X_stationary.shape[0]}")
        else:
            X_stationary = X_stationary

        n_obs_final = X_stationary.shape[0]
        if n_obs_final <= p_max + 1:
            p_max = max(1, n_obs_final - 2)
            if p_max < 1:
                print(f"[WARN] Not enough observations after differencing. Returning zero graph.")
                return torch.zeros(d_out, d_out, device=device), pca_model, 0
            print(f"[INFO] Reduced p_max to {p_max} based on available observations.")

        best_p = None
        best_bic = np.inf
        try:
            model = VAR(X_stationary)
            for p in range(1, p_max + 1):
                try:
                    res = model.fit(p)
                    bic = float(np.asarray(res.bic))
                    if bic < best_bic:
                        best_bic = bic
                        best_p = p
                except Exception as e:
                    # skip invalid p
                    continue
        except Exception as e:
            best_p = 1

        if best_p is None:
            best_p = 1
        print(f"[INFO] Selected VAR lag p = {best_p} by BIC (p_max tested up to {p_max})")

        G = np.zeros((d_out, d_out), dtype=float)

        for i in range(d_out):        # predictor
            for j in range(d_out):    # target
                if i == j:
                    continue
                try:
                    series_i = X_stationary[:, i]
                    series_j = X_stationary[:, j]
                    data_ij = np.column_stack([series_j, series_i])  # target, predictor
                    res = grangercausalitytests(data_ij, maxlag=best_p, verbose=False)
                    lag_res = res.get(best_p)
                    p_val = None
                    if lag_res is not None:
                        try:
                            p_val = lag_res[0]['ssr_ftest'][1]
                        except Exception:
                            for entry in lag_res:
                                if isinstance(entry, dict) and 'ssr_ftest' in entry:
                                    p_val = entry['ssr_ftest'][1]
                                    break
                    if p_val is None:
                        continue
                    if p_val < pval_threshold:
                        G[i, j] = 1.0
                except Exception as e:
                    print(f"[WARN] granger failed for {i}->{j}: {e}")
                    continue

        G_tensor = torch.tensor(G, dtype=torch.float32, device=device)
        return G_tensor

    def compute_cost_matrix(self, src_feat, trg_feat, Gs, Gt, lam=1.0):
        """
        Compute cost matrix combining feature distances and Granger graph distance.
        """
        N, D = src_feat.shape
        M = trg_feat.shape[0]
        C = torch.zeros(N, M, device=src_feat.device)
        
        # Compute feature distances (Euclidean distance squared)
        feature_dist = torch.cdist(src_feat, trg_feat, p=2) ** 2
        
        # Compute graph distance more meaningfully
        # Use Frobenius norm of the difference between graphs
        graph_diff = torch.norm(Gs - Gt, p='fro')

        # # normalize this
        # graph_diff = 0
        # for i in Gs:
        #     for j in Gt:
        #         graph_diff = i-j
        
        # Add graph distance as a constant penalty to all pairs
        # This makes the cost matrix more discriminative
        C = feature_dist + lam * graph_diff
        
        return C

    def compute_transferable_distance(self, feat_s, feat_t):
        clf = svm.LinearSVC()

        feat_s_np = feat_s.detach().cpu().numpy()
        feat_t_np = feat_t.detach().cpu().numpy()

        if len(feat_s_np) == 0 or len(feat_t_np) == 0:
            print("[Warning] Empty feature set given to compute_transferable_distance. Returning distance 1.0")
            return 1.0  # max distance, fallback

        X = np.concatenate([feat_s_np, feat_t_np])
        y = np.concatenate([
            np.zeros(len(feat_s_np)),
            np.ones(len(feat_t_np))
        ])

        if len(np.unique(y)) < 2:
            print("[Warning] Only one class present in domain labels. Returning distance 1.0")
            return 1.0

        try:
            clf.fit(X, y)
            score = clf.score(X, y)
            d = 2 * (1 - 2 * score)
        except Exception as e:
            print(f"[Error] SVM training failed: {e}. Returning fallback distance.")
            d = 1.0

        return d


    def solve_ot_plan(self, C, reg=0.05):
        """
        Solve OT plan using Sinkhorn (via POT).
        """
        C = C / (C.max() + 1e-8) # Normalization of C
        n, m = C.shape
        a = np.ones((n,)) / n
        b = np.ones((m,)) / m
        
        # Add debugging for OT solver
        print(f"OT solver - n: {n}, m: {m}, reg: {reg}")
        print(f"Cost matrix C - min: {C.min().item():.6f}, max: {C.max().item():.6f}")
        
        try:
            gamma = ot.sinkhorn(a, b, C.detach().cpu().numpy(), reg , numItermax=1000)
            gamma = torch.tensor(gamma, device=C.device, dtype=torch.float32)
            print(f"OT solver successful - gamma shape: {gamma.shape}")
            return gamma
        except Exception as e:
            print(f"OT solver failed: {e}")
            # Fallback: return uniform transport plan
            gamma = torch.ones(n, m, device=C.device) / (n * m)
            return gamma

    def compute_uncertainty(self, softmax_output):
        """
        Compute entropy for pseudo-labeling.
        """
        return -torch.sum(softmax_output * torch.log(softmax_output + 1e-6), dim=1)

    def select_confident(self, entropy, threshold=0.5):
        """
        Select low-entropy (confident) predictions.
        """
        print("Mean entropy:", entropy.mean().item())
        return entropy < threshold

    def compute_losses(self, src_feat, trg_feat, src_y, trg_logits, pseudo_labels, mask, cost_matrix, gamma, alpha, beta):
        """
        Compute total loss with classification, OT, and pseudo-labeling terms.
        """
        loss_cls = self.cross_entropy(self.classifier(src_feat), src_y)
        loss_ot = torch.sum(gamma * cost_matrix)
        
        # Add detailed debugging for OT loss
        print(f"OT Loss components:")
        print(f"  - gamma sum: {gamma.sum().item():.6f}")
        print(f"  - cost_matrix sum: {cost_matrix.sum().item():.6f}")
        print(f"  - gamma * cost_matrix sum: {torch.sum(gamma * cost_matrix).item():.6f}")
        print(f"  - Final OT loss: {loss_ot.item():.6f}")
        
        print("Confident samples:", mask.sum().item())
        if mask.any():
            loss_pl = self.cross_entropy(trg_logits[mask], pseudo_labels[mask])
        else:
            loss_pl = torch.tensor(0.0, device=src_feat.device)
            
        total_loss = loss_cls + alpha * loss_ot + beta * loss_pl
        # total_loss = loss_cls + alpha*loss_ot ## For w/o ot abilation
        # total_loss = loss_cls
        return total_loss, loss_cls.item(), loss_ot.item(), loss_pl.item()

        
    def update(self, src_x, src_y, trg_x):
        self.optimizer.zero_grad()
        
        print("=" * 50)
        print("CausalOT UPDATE STEP")
        print("=" * 50)
        
        # Step 1: Granger Causal Graphs
        print("Step 1: Computing Granger causal graphs...")
        Gs = self.compute_granger_graph(src_x)
        Gt = self.compute_granger_graph(trg_x)
        print(f"Granger graphs - Gs sum: {Gs.sum().item()}, Gt sum: {Gt.sum().item()}")

        print("Computing the granger graph for source domain")
        
        # Step 2: Feature Encoding
        print("Step 2: Feature encoding...")
        src_feat, _ = self.feature_extractor(src_x)
        trg_feat, _ = self.feature_extractor(trg_x)
        print(f"Feature shapes - src: {src_feat.shape}, trg: {trg_feat.shape}")
        
        
        # Step 3: Compute Cost Matrix
        print("Step 3: Computing cost matrix...")
        cost_matrix = self.compute_cost_matrix(src_feat, trg_feat, Gs, Gt, lam=self.hparams.get("lambda_causal", 1.0))

        # Step 3.1 : compute transferable distance
        print("Step 3.1: Computing transferable distance...")
        transferable_distance = self.compute_transferable_distance(src_feat, trg_feat)
        print(f"Transferable distance: {transferable_distance}")
        
        # Step 4: Solve OT Plan
        # cost_matrix = cost_matrix / cost_matrix.max() if cost_matrix.max() > 0 else cost_matrix
        
        # Add debugging information
        print(f"Cost matrix stats - min: {cost_matrix.min().item():.6f}, max: {cost_matrix.max().item():.6f}, mean: {cost_matrix.mean().item():.6f}")
        
        gamma = self.solve_ot_plan(cost_matrix, reg=self.hparams.get("reg_ot", 0.01))
        
        # Debug gamma (transport plan)
        print(f"Gamma stats - min: {gamma.min().item():.6f}, max: {gamma.max().item():.6f}, mean: {gamma.mean().item():.6f}")
        # Step 5: Pseudo-labeling
        with torch.no_grad():
            trg_logits = self.classifier(trg_feat)
            temperature = 1.7
            trg_softmax = F.softmax(trg_logits / temperature, dim=1)
            entropy = self.compute_uncertainty(trg_softmax)
            mask = self.select_confident(entropy, threshold=self.hparams.get("pl_threshold", 0.5))
            pseudo_labels = torch.argmax(trg_softmax, dim=1)
        # Step 6 & 7: Compute Losses and Backprop
        print("Step 6: Computing losses...")
        total_loss, loss_cls, loss_ot, loss_pl = self.compute_losses(
            src_feat, trg_feat, src_y, trg_logits, pseudo_labels, mask, cost_matrix, gamma,
            alpha=self.hparams.get("alpha", 1.0),
            beta=self.hparams.get("beta", 5.0)
        )
        
        print("Step 7: Backpropagation...")
        total_loss.backward()
        self.optimizer.step()
        
        print(f"Final losses - Total: {total_loss.item():.6f}, Cls: {loss_cls:.6f}, OT: {loss_ot:.6f}, PL: {loss_pl:.6f}")
        print("=" * 50)
        
        return {
            'Loss_total': total_loss.item(),
            'Loss_cls': loss_cls,
            'Loss_ot': loss_ot,
            'Loss_pl': loss_pl,
            'Num_confident': mask.sum().item(),
            'Transferable_distance': transferable_distance
        }