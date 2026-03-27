import torch
import torch.nn.functional as F
import os
import pandas as pd
import numpy as np
import warnings
import sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)
warnings.simplefilter("ignore", category=RuntimeWarning)
np.seterr(all="ignore")
import copy
import diptest
from sklearn.cluster import KMeans
from algorithms.TFAC import TFAC
from sklearn.metrics import classification_report, accuracy_score
from dataloader.uni_dataloader import data_generator
from configs.data_model_configs import get_dataset_class
from configs.hparams import get_hparams_class
from utils import fix_randomness, copy_Files, starting_logs, save_checkpoint, _calc_metrics, calculate_risk
from algorithms.algorithms import get_algorithm_class
from models.models import get_backbone_class
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
import time
import psutil
import gc

torch.backends.cudnn.benchmark = True  
np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)

class cross_domain_trainer(object):
    """
   This class contain the main training functions for our AdAtime
    """
    def __init__(self, args):
        self.da_method = args.da_method  # Selected  DA Method
        self.dataset = args.dataset  # Selected  Dataset
        self.backbone = args.backbone
        self.device = torch.device(args.device)  # device

        self.run_description = args.run_description
        self.experiment_description = args.experiment_description

        self.best_acc = 0
        # paths
        self.home_path = os.getcwd()
        self.save_dir = args.save_dir
        self.data_path = os.path.join(args.data_path, self.dataset)
        self.create_save_dir()

        # Specify runs
        self.num_runs = args.num_runs

        # get dataset and base model configs
        self.dataset_configs, self.hparams_class = self.get_configs()

        # to fix dimension of features in classifier and discriminator networks.
        self.dataset_configs.final_out_channels = self.dataset_configs.tcn_final_out_channles if args.backbone == "TCN" else self.dataset_configs.final_out_channels

        # Specify number of hparams
        self.default_hparams = {**self.hparams_class.alg_hparams[self.da_method],
                                **self.hparams_class.train_params}

        # Initialize logging DataFrames
        self.training_logs = []
        self.evaluation_logs = []
        self.model_info_logs = []
        self.memory_logs = []
        self.final_results_logs = []

    def log_model_info(self, algorithm, scenario, run_id):
        """Log model architecture and parameter information"""
        total_params = sum(p.numel() for p in algorithm.parameters())
        trainable_params = sum(p.numel() for p in algorithm.parameters() if p.requires_grad)
        
        model_info = {
            'scenario': scenario,
            'run_id': run_id,
            'method': self.da_method,
            'backbone': self.backbone,
            'dataset': self.dataset,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'feature_extractor_params': sum(p.numel() for p in algorithm.feature_extractor.parameters()),
            'classifier_params': sum(p.numel() for p in algorithm.classifier.parameters()),
            'learning_rate': self.hparams.get('learning_rate', 'N/A'),
            'batch_size': self.hparams.get('batch_size', 'N/A'),
            'num_epochs': self.hparams.get('num_epochs', 'N/A'),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.model_info_logs.append(model_info)
        self.logger.debug("=" * 60)
        self.logger.debug("MODEL ARCHITECTURE INFORMATION")
        self.logger.debug("=" * 60)
        self.logger.debug(f"Method: {self.da_method}")
        self.logger.debug(f"Backbone: {self.backbone}")
        self.logger.debug(f"Dataset: {self.dataset}")
        self.logger.debug(f"Total Parameters: {total_params:,}")
        self.logger.debug(f"Trainable Parameters: {trainable_params:,}")
        self.logger.debug(f"Feature Extractor Parameters: {sum(p.numel() for p in algorithm.feature_extractor.parameters()):,}")
        self.logger.debug(f"Classifier Parameters: {sum(p.numel() for p in algorithm.classifier.parameters()):,}")
        self.logger.debug(f"Learning Rate: {self.hparams.get('learning_rate', 'N/A')}")
        self.logger.debug(f"Batch Size: {self.hparams.get('batch_size', 'N/A')}")
        self.logger.debug(f"Number of Epochs: {self.hparams.get('num_epochs', 'N/A')}")
        self.logger.debug("=" * 60)

    def log_memory_usage(self, epoch, step=None):
        """Log memory usage information"""
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        
        memory_log = {
            'epoch': epoch,
            'step': step if step is not None else 'N/A',
            'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size in MB
            'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size in MB
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.memory_logs.append(memory_log)
        
        if step is None:  # Log at epoch level
            self.logger.debug(f"Memory Usage - Epoch {epoch}: RSS={memory_log['rss_mb']:.2f}MB, VMS={memory_log['vms_mb']:.2f}MB")

    def log_training_progress(self, epoch, loss_avg_meters, acc, f1, H, training_time, scenario, run_id, phase='training'):
        """Log detailed training progress"""
        # Log to console and file
        self.logger.debug(f'[Epoch : {epoch}/{self.hparams["num_epochs"]}] - {phase.upper()}')
        self.logger.debug(f'Target Accuracy: {acc:.4f}%')
        self.logger.debug(f'Target F1 Score: {f1:.4f}')
        self.logger.debug(f'H-Score: {H:.4f}')
        self.logger.debug(f'Training Time: {training_time:.2f}s')
        
        # Log all losses
        for key, val in loss_avg_meters.items():
            self.logger.debug(f'{key}\t: {val.avg:.6f}')
        
        self.logger.debug(f'Best F1 so far: {self.best_acc:.4f}')
        self.logger.debug('-' * 50)
        
        # Store in DataFrame for CSV export
        training_log = {
            'scenario': scenario,
            'run_id': run_id,
            'epoch': epoch,
            'phase': phase,
            'accuracy': acc,
            'f1_score': f1,
            'h_score': H,
            'best_f1': self.best_acc,
            'training_time': training_time,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Add all loss values
        for key, val in loss_avg_meters.items():
            training_log[f'loss_{key.lower()}'] = val.avg
        
        self.training_logs.append(training_log)

    def log_evaluation_results(self, acc, f1, H, scenario, run_id, phase='training'):
        """Log evaluation results"""
        eval_log = {
            'scenario': scenario,
            'run_id': run_id,
            'phase': phase,
            'accuracy': acc,
            'f1_score': f1,
            'h_score': H,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.evaluation_logs.append(eval_log)
        
        self.logger.debug(f"EVALUATION RESULTS - {phase.upper()}")
        self.logger.debug(f"Accuracy: {acc:.4f}%")
        self.logger.debug(f"F1 Score: {f1:.4f}")
        self.logger.debug(f"H-Score: {H:.4f}")
        self.logger.debug("=" * 50)

    def save_logs_to_csv(self):
        """Save all logs to separate CSV files"""
        # Save training logs
        if self.training_logs:
            training_df = pd.DataFrame(self.training_logs)
            training_path = os.path.join(self.exp_log_dir, 'training_progress.csv')
            training_df.to_csv(training_path, index=False)
            self.logger.debug(f"Training logs saved to: {training_path}")
        
        # Save evaluation logs
        if self.evaluation_logs:
            eval_df = pd.DataFrame(self.evaluation_logs)
            eval_path = os.path.join(self.exp_log_dir, 'evaluation_results.csv')
            eval_df.to_csv(eval_path, index=False)
            self.logger.debug(f"Evaluation logs saved to: {eval_path}")
        
        # Save model info logs
        if self.model_info_logs:
            model_df = pd.DataFrame(self.model_info_logs)
            model_path = os.path.join(self.exp_log_dir, 'model_architecture.csv')
            model_df.to_csv(model_path, index=False)
            self.logger.debug(f"Model info saved to: {model_path}")
        
        # Save memory logs
        if self.memory_logs:
            memory_df = pd.DataFrame(self.memory_logs)
            memory_path = os.path.join(self.exp_log_dir, 'memory_usage.csv')
            memory_df.to_csv(memory_path, index=False)
            self.logger.debug(f"Memory logs saved to: {memory_path}")
        
        # Save final results
        if self.final_results_logs:
            final_df = pd.DataFrame(self.final_results_logs)
            final_path = os.path.join(self.exp_log_dir, 'final_results.csv')
            final_df.to_csv(final_path, index=False)
            self.logger.debug(f"Final results saved to: {final_path}")

    def train(self):
        run_name = f"{self.run_description}"
        self.hparams = self.default_hparams
        # Logging
        self.exp_log_dir = os.path.join(self.save_dir, self.experiment_description, run_name)
        os.makedirs(self.exp_log_dir, exist_ok=True)
        copy_Files(self.exp_log_dir)  # save a copy of training files:

        scenarios = self.dataset_configs.scenarios  # return the scenarios given a specific dataset.
        self.trg_acc_list = []
        df_a = pd.DataFrame(columns=['scenario','run_id','accuracy','f1','H-score'])
        df_c = pd.DataFrame(columns=['scenario','run_id','accuracy','f1','H-score'])
        
        for i in scenarios:
            src_id = i[0]
            trg_id = i[1]
            scenario_name = f"{src_id}_to_{trg_id}"
            
            for run_id in range(self.num_runs):  # specify number of consecutive runs
                # fixing random seed
                fix_randomness(run_id)
                self.logger, self.scenario_log_dir = starting_logs(self.dataset, self.da_method, self.exp_log_dir,
                                                                   src_id, trg_id, run_id)
                self.fpath = os.path.join(self.home_path, self.scenario_log_dir, 'backbone.pth')
                self.cpath = os.path.join(self.home_path, self.scenario_log_dir, 'classifier.pth')
                self.best_acc = 0
                # Load data
                self.load_data(src_id, trg_id)
                
                if self.da_method =='DANCE':
                # get algorithm
                    algorithm_class = get_algorithm_class(self.da_method)
                    backbone_fe = get_backbone_class(self.backbone)
                    algorithm = algorithm_class(backbone_fe, self.dataset_configs, self.hparams, self.device, len(self.trg_train_dl.dataset))
                else:
                    algorithm = TFAC(self.dataset_configs, self.hparams, self.device)

                algorithm.to(self.device)
                self.algorithm = algorithm
                
                # Log model information
                self.log_model_info(algorithm, scenario_name, run_id)
                
                tar_uni_label_train, pri_class = self.preprocess_labels(self.src_train_dl, self.trg_train_dl)
                tar_uni_label_test, pri_class = self.preprocess_labels(self.src_train_dl, self.trg_test_dl)
                size_ltrain, size_ltest = len(tar_uni_label_train),len(tar_uni_label_test)
                
                for epoch in range(1, self.hparams["num_epochs"] + 1):
                    epoch_start_time = time.time()
                    
                    joint_loaders = enumerate(zip(self.src_train_dl, self.trg_train_dl))
                    len_dataloader = min(len(self.src_train_dl), len(self.trg_train_dl))
                    algorithm.train()
                    
                    for step, ((src_x, src_y, _), (trg_x, _, trg_index)) in joint_loaders:
                        src_x, src_y, trg_x, trg_index = src_x.float().to(self.device), src_y.long().to(self.device), \
                                              trg_x.float().to(self.device), trg_index.to(self.device)
                        if self.da_method=='DANCE':
                            algorithm.update(src_x, src_y, trg_x, trg_index, step, epoch, len_dataloader)
                        else: 
                            algorithm.update(src_x, src_y, trg_x)
                    
                    # Log memory usage at epoch level
                    self.log_memory_usage(epoch)
                    
                    # Calculate training time
                    epoch_time = time.time() - epoch_start_time
                    
                    # Evaluate
                    if self.da_method=='DANCE':
                        acc, f1, H = self.evaluate_dance(size_ltest)
                    else:
                        acc, f1, H = self.evaluate_tfac(self.trg_test_dl.dataset.y_data)
                    
                    # Log training progress
                    self.log_training_progress(epoch, {}, acc, f1, H, epoch_time, scenario_name, run_id, 'training')
                    self.log_evaluation_results(acc, f1, H, scenario_name, run_id, 'training')
                
                log = {'scenario':i,'run_id':run_id,'accuracy':acc,'f1':f1,'H-score':H}
                df_a = df_a.append(log, ignore_index=True)
                # Step 2: correct
                

                if self.da_method=='TFAC':
                    print("===== TFAC Correction Phase =====")
                    dis2proto_a = self.calc_distance(size_ltrain, self.trg_train_dl)
                    dis2proto_a_test = self.calc_distance(size_ltest, self.trg_test_dl)
                    
                    for epoch in range(1, self.hparams["num_epochs"] + 1):
                        correction_start_time = time.time()
                        
                        joint_loaders = enumerate(zip(self.src_train_dl, self.trg_train_dl))
                        len_dataloader = min(len(self.src_train_dl), len(self.trg_train_dl))
                        algorithm.train()
                        
                        for step, ((src_x, src_y, _), (trg_x, _, trg_index)) in joint_loaders:
                            src_x, src_y, trg_x, trg_index = src_x.float().to(self.device), src_y.long().to(self.device), \
                                                trg_x.float().to(self.device), trg_index.to(self.device)
                            algorithm.correct(src_x, src_y, trg_x)
                        
                        # Log memory usage
                        self.log_memory_usage(epoch)
                        
                        # Evaluate
                        acc, f1, H = self.evaluate_tfac(self.trg_test_dl.dataset.y_data)
                        correction_time = time.time() - correction_start_time
                        
                        # Log correction progress
                        self.log_training_progress(epoch, {}, acc, f1, H, correction_time, scenario_name, run_id, 'correction')
                        self.log_evaluation_results(acc, f1, H, scenario_name, run_id, 'correction')
                    
                    dis2proto_c = self.calc_distance(size_ltrain, self.trg_train_dl)
                    dis2proto_c_test = self.calc_distance(size_ltest, self.trg_test_dl)
                    c_list = self.learn_t(dis2proto_a, dis2proto_c)
                    print(c_list)
                    self.trg_true_labels = tar_uni_label_test
                    acc, f1, H = self.detect_private(dis2proto_a_test, dis2proto_c_test, tar_uni_label_test, c_list)
                
                log = {'scenario':i,'run_id':run_id,'accuracy':acc,'f1':f1,'H-score':H}
                df_c = df_c.append(log, ignore_index=True)
                
                # Store final results
                final_result = {
                    'scenario': scenario_name,
                    'run_id': run_id,
                    'method': self.da_method,
                    'final_accuracy': acc,
                    'final_f1': f1,
                    'final_h_score': H,
                    'best_f1_during_training': self.best_acc,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                }
                self.final_results_logs.append(final_result)
        
        self.save_result(df_a,'average_align.csv')
        self.save_result(df_c,'average_correct.csv')
        
        # Save all detailed logs
        self.save_logs_to_csv()
        
        # Log final summary
        self.logger.debug("=" * 60)
        self.logger.debug("EXPERIMENT COMPLETED")
        self.logger.debug("=" * 60)
        self.logger.debug(f"Total scenarios: {len(scenarios)}")
        self.logger.debug(f"Total runs per scenario: {self.num_runs}")
        self.logger.debug(f"Method: {self.da_method}")
        self.logger.debug(f"Dataset: {self.dataset}")
        self.logger.debug(f"Backbone: {self.backbone}")
        self.logger.debug("All logs saved to separate CSV files in the experiment directory.")

    def detect_private(self, d1, d2, tar_uni_label, c_list):
        diff = np.abs(d2-d1)
        for i in range(6):
            cat = np.where(self.trg_pred_labels==i)
            cc = diff[cat]
            if cc.shape[0]>3:
                dip, pval = diptest.diptest(diff[cat])
                if dip < 0.05:
                    print("contain private")
                    # gm = GaussianMixture(n_components=2, random_state=0,max_iter=5000, n_init=50).fit(diff[cat].reshape(-1, 1))
                    # c =  max(gm.means_)
                    # kmeans = KMeans(n_clusters=2, random_state=0,max_iter=5000, n_init=50, init="random").fit(diff[cat].reshape(-1, 1))
                    # c = max(kmeans.cluster_centers_)
                    c = c_list[i]
                    m1 = np.where(diff>c)
                    m2 = np.where(self.trg_pred_labels==i)
                    mask = np.intersect1d(m1, m2)
                    # print(m1, m2, mask)
                    self.trg_pred_labels[mask] = -1
        accuracy = accuracy_score(tar_uni_label, self.trg_pred_labels)
        f1 = f1_score(self.trg_pred_labels, tar_uni_label, pos_label=None, average="macro")
        return accuracy*100, f1, self.H_score()

    def preprocess_labels(self, source_loader, target_loader):
        trg_y= copy.deepcopy(target_loader.dataset.y_data)
        src_y = source_loader.dataset.y_data
        pri_c = np.setdiff1d(trg_y, src_y)
        mask = np.isin(trg_y, pri_c)
        trg_y[mask] = -1
        return trg_y, pri_c


    def learn_t(self,d1,d2):
        diff = np.abs(d2-d1)
        c_list= []
        for i in range(6):
            cat = np.where(self.trg_train_dl.dataset.y_data==i)
            cc = diff[cat]
            if cc.shape[0]>3:
                dip, pval = diptest.diptest(diff[cat])
                print(i, dip)
                if dip < 0.05:
                    kmeans = KMeans(n_clusters=2, random_state=0,max_iter=5000, n_init=50, init="random").fit(diff[cat].reshape(-1, 1))
                    c = max(kmeans.cluster_centers_)
                else:
                    c = 1e10
            else: 
                c = 1e10
            c_list.append(c)
        return c_list

    def calc_distance(self, len_y, dataloader):
        feature_extractor = self.algorithm.encoder.to(self.device)
        classifier = self.algorithm.classifier.to(self.device)
        feature_extractor.eval()
        classifier.eval()
        
        proto = classifier.logits.weight.data
        # norm = proto.norm(p=2, dim=1, keepdim=True)
        # proto = proto.div(norm.expand_as(norm))
        trg_drift = np.zeros(len_y)
        cos = torch.nn.CosineSimilarity(dim=1,eps=1e-6)

        with torch.no_grad():
            for data, labels, trg_index in dataloader:
                data = data.float().to('cuda')
                labels = labels.view((-1)).long().to('cuda')
                features,_ = feature_extractor(data)
                predictions = classifier(features.detach())
                pred_label = torch.argmax(predictions, dim=1)
                proto_M = torch.vstack([proto[l,:] for l in pred_label])
                angle_c = cos(features,proto_M)**2
                # dist = (torch.max(predictions,1).values).div(torch.log(angle_c))
                trg_drift[trg_index] = angle_c.cpu().numpy()
        return trg_drift

    def evaluate_dance(self, labels, threshold=1.6):
        feature_extractor = self.algorithm.feature_extractor.to(self.device)
        classifier = self.algorithm.classifier.to(self.device)
        feature_extractor.eval()
        classifier.eval()
        data = copy.deepcopy(self.trg_test_dl.dataset.x_data).float().to('cuda')
        labels = labels.view((-1)).long().to(self.device)
        features = feature_extractor(data)
        out_t = classifier(features)
        out_t = F.softmax(out_t,dim=-1)
        entr = -torch.sum(out_t * torch.log(out_t), 1).data.cpu().numpy()
        pred = out_t.argmax(dim=1)
        # pred_cls = pred.cpu().numpy()
        pred = pred.cpu().numpy()

        pred_unk = np.where(entr > threshold)
        pred[pred_unk[0]] = -1
        accuracy = accuracy_score(labels.cpu().numpy(), pred)
        f1 = f1_score(pred, labels.cpu().numpy(), pos_label=None, average="macro")
        self.trg_pred_labels = pred
        self.trg_true_labels = labels.cpu().numpy()
        return accuracy*100, f1, self.H_score()

    def evaluate_tfac(self, labels):
        feature_extractor = self.algorithm.encoder.to(self.device)
        classifier = self.algorithm.classifier.to(self.device)
        feature_extractor.eval()
        classifier.eval()
        data = copy.deepcopy(self.trg_test_dl.dataset.x_data).float().to('cuda')
        labels = labels.view((-1)).long().to(self.device)
        features, _ = feature_extractor(data)
        predictions = classifier(features)
        pred = predictions.argmax(dim=1)
        pred = pred.cpu().numpy()
        accuracy = accuracy_score(labels.cpu().numpy(), pred)
        f1 = f1_score(pred, labels.cpu().numpy(), pos_label=None, average="macro")
        self.trg_pred_labels = pred
        self.trg_true_labels = labels.cpu().numpy()
        return accuracy*100, f1, self.H_score()

    def H_score(self):
        class_c = np.where(self.trg_true_labels!=-1)
        class_p = np.where(self.trg_true_labels==-1)
        label_c, pred_c = self.trg_true_labels[class_c], self.trg_pred_labels[class_c]
        label_p, pred_p = self.trg_true_labels[class_p], self.trg_pred_labels[class_p]
        acc_c = accuracy_score(label_c, pred_c)
        acc_p = accuracy_score(label_p, pred_p)
        # print(acc_c, acc_p)
        if acc_c ==0 or acc_p==0:
            H = 0
        else:
            H = 2*acc_c * acc_p/(acc_p+acc_c)
        return H

    def save_result(self, df, name):
        mean_acc = df.groupby('scenario', as_index=False, sort=False)['accuracy'].mean()
        mean_f1 = df.groupby('scenario', as_index=False, sort=False)['f1'].mean()
        mean_H = df.groupby('scenario', as_index=False, sort=False)['H-score'].mean()
        std_acc = df.groupby('scenario', as_index=False, sort=False)['accuracy'].std()
        std_f1 = df.groupby('scenario', as_index=False, sort=False)['f1'].std()
        std_H = df.groupby('scenario', as_index=False, sort=False)['H-score'].std()
        result = pd.concat(objs=(iDF.set_index('scenario') for iDF in (mean_acc, mean_f1, mean_H,std_acc,std_f1,std_H)),
                axis=1, join='inner').reset_index()
        print(result)
        path =  os.path.join(self.exp_log_dir, name)
        result.to_csv(path)  

    def get_configs(self):
        dataset_class = get_dataset_class(self.dataset)
        hparams_class = get_hparams_class(self.dataset)
        return dataset_class(), hparams_class()

    def load_data(self, src_id, trg_id):
        self.src_train_dl, self.src_test_dl = data_generator(self.data_path, src_id, self.dataset_configs,
                                                             self.hparams)
        self.trg_train_dl, self.trg_test_dl = data_generator(self.data_path, trg_id, self.dataset_configs,
                                                             self.hparams)
        self.few_shot_dl = few_shot_data_generator(self.trg_test_dl)

    def create_save_dir(self):
        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)

    def preprocess_labels(self, src_train_dl, trg_train_dl):
        # Implementation for preprocessing labels
        # This is a placeholder - you'll need to implement the actual logic
        pass

    def calc_distance(self, size_ltrain, trg_train_dl):
        # Implementation for calculating distance
        # This is a placeholder - you'll need to implement the actual logic
        pass

    def learn_t(self, dis2proto_a, dis2proto_c):
        # Implementation for learning t
        # This is a placeholder - you'll need to implement the actual logic
        pass

    def detect_private(self, dis2proto_a_test, dis2proto_c_test, tar_uni_label_test, c_list):
        # Implementation for detecting private classes
        # This is a placeholder - you'll need to implement the actual logic
        pass

    def evaluate_dance(self, size_ltest):
        # Implementation for DANCE evaluation
        # This is a placeholder - you'll need to implement the actual logic
        pass

    def evaluate_tfac(self, y_data):
        # Implementation for TFAC evaluation
        # This is a placeholder - you'll need to implement the actual logic
        pass