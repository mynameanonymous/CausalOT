import torch
import torch.nn.functional as F
import os
import pandas as pd
import numpy as np
import warnings
import sklearn.exceptions
warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)
import collections
import time
import psutil
import gc
from tqdm import tqdm

from sklearn.metrics import classification_report, accuracy_score
from dataloader.dataloader import data_generator, few_shot_data_generator, generator_percentage_of_data
from configs.data_model_configs import get_dataset_class
from configs.hparams import get_hparams_class
from algorithms.utils import fix_randomness, copy_Files, starting_logs, save_checkpoint, _calc_metrics
from algorithms.utils import calc_dev_risk, calculate_risk
from algorithms.algorithms import get_algorithm_class
# from algorithms.RAINCOAT import RAINCOAT
from algorithms.CausalOT import CausalOT
from models.models import get_backbone_class
from algorithms.utils import AverageMeter
from sklearn.metrics import f1_score
import warnings
np.warnings = warnings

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

        # Add epoch logging control parameter
        self.epoch_log_frequency = getattr(args, 'epoch_log_frequency', 1)  # Default to log every epoch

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
        self.epoch_results_logs = []  # New list for epoch-level results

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
        print(f"Added model info log for scenario {scenario}, run {run_id}")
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

    def log_training_progress(self, epoch, loss_avg_meters, acc, f1, training_time, scenario, run_id):
        """Log detailed training progress"""
        # Log to console and file
        self.logger.debug(f'[Epoch : {epoch}/{self.hparams["num_epochs"]}]')
        self.logger.debug(f'Target Accuracy: {acc:.4f}%')
        self.logger.debug(f'Target F1 Score: {f1:.4f}')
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
            'accuracy': acc,
            'f1_score': f1,
            'best_f1': self.best_acc,
            'training_time': training_time,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Add all loss values
        for key, val in loss_avg_meters.items():
            training_log[f'loss_{key.lower()}'] = val.avg
        
        self.training_logs.append(training_log)
        print(f"Added training log for epoch {epoch}, scenario {scenario}, run {run_id}")

    def log_evaluation_results(self, acc, f1, scenario, run_id, phase='training'):
        """Log evaluation results"""
        eval_log = {
            'scenario': scenario,
            'run_id': run_id,
            'phase': phase,
            'accuracy': acc,
            'f1_score': f1,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.evaluation_logs.append(eval_log)
        
        self.logger.debug(f"EVALUATION RESULTS - {phase.upper()}")
        self.logger.debug(f"Accuracy: {acc:.4f}%")
        self.logger.debug(f"F1 Score: {f1:.4f}")
        self.logger.debug("=" * 50)
        print(f"Added evaluation log for {phase} phase, scenario {scenario}, run {run_id}")

    def log_epoch_results(self, epoch, acc, f1, loss_avg_meters, scenario, run_id):
        """Log epoch-level results for CSV export"""
        # Helper function to safely get loss value
        def get_loss_value(loss_name):
            if loss_name in loss_avg_meters:
                return loss_avg_meters[loss_name].avg
            return 0.0
        
        epoch_log = {
            'scenario': scenario,
            'run_id': run_id,
            'epoch': epoch,
            'accuracy': acc,
            'f1': f1,
            'total_loss': get_loss_value('Loss_total'),
            'ot_loss': get_loss_value('Loss_ot'),
            'pl_loss': get_loss_value('Loss_pl'),
            'cls_loss': get_loss_value('Loss_cls'),
            'num_confident': get_loss_value('Num_confident'),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.epoch_results_logs.append(epoch_log)
        print(f"Added epoch {epoch} results for scenario {scenario}, run {run_id}")

    def save_epoch_results_csv(self, scenario, run_id):
        """Save epoch results to CSV for specific scenario and run"""
        # Filter logs for this specific scenario and run
        scenario_run_logs = [log for log in self.epoch_results_logs 
                           if log['scenario'] == scenario and log['run_id'] == run_id]
        
        if scenario_run_logs:
            # Create scenario-specific directory
            scenario_dir = os.path.join(self.scenario_log_dir, 'epoch_results')
            os.makedirs(scenario_dir, exist_ok=True)
            
            # Save to CSV
            df = pd.DataFrame(scenario_run_logs)
            csv_path = os.path.join(scenario_dir, f'results_epoch_{scenario}_run_{run_id}.csv')
            df.to_csv(csv_path, index=False)
            print(f"Epoch results saved to: {csv_path}")
            self.logger.debug(f"Epoch results saved to: {csv_path}")
        else:
            print(f"No epoch results found for scenario {scenario}, run {run_id}")

    def save_logs_to_csv(self):
        """Save all logs to separate CSV files"""
        print(f"Saving logs to directory: {self.exp_log_dir}")
        print(f"Training logs count: {len(self.training_logs)}")
        print(f"Evaluation logs count: {len(self.evaluation_logs)}")
        print(f"Model info logs count: {len(self.model_info_logs)}")
        print(f"Memory logs count: {len(self.memory_logs)}")
        print(f"Final results logs count: {len(self.final_results_logs)}")
        print(f"Epoch results logs count: {len(self.epoch_results_logs)}")
        
        import os
        # Save training logs
        if self.training_logs:
            training_df = pd.DataFrame(self.training_logs)
            training_path = os.path.join(self.exp_log_dir, 'training_progress.csv')
            training_df.to_csv(training_path, index=False)
            print(f"Training logs saved to: {training_path}")
            self.logger.debug(f"Training logs saved to: {training_path}")
        
        # Save evaluation logs
        if self.evaluation_logs:
            eval_df = pd.DataFrame(self.evaluation_logs)
            eval_path = os.path.join(self.exp_log_dir, 'evaluation_results.csv')
            eval_df.to_csv(eval_path, index=False)
            print(f"Evaluation logs saved to: {eval_path}")
            self.logger.debug(f"Evaluation logs saved to: {eval_path}")
        
        # Save model info logs
        if self.model_info_logs:
            model_df = pd.DataFrame(self.model_info_logs)
            model_path = os.path.join(self.exp_log_dir, 'model_architecture.csv')
            model_df.to_csv(model_path, index=False)
            print(f"Model info saved to: {model_path}")
            self.logger.debug(f"Model info saved to: {model_path}")
        
        # Save memory logs
        if self.memory_logs:
            memory_df = pd.DataFrame(self.memory_logs)
            memory_path = os.path.join(self.exp_log_dir, 'memory_usage.csv')
            memory_df.to_csv(memory_path, index=False)
            print(f"Memory logs saved to: {memory_path}")
            self.logger.debug(f"Memory logs saved to: {memory_path}")
        
        # Save final results
        if self.final_results_logs:
            final_df = pd.DataFrame(self.final_results_logs)
            final_path = os.path.join(self.exp_log_dir, 'final_results.csv')
            final_df.to_csv(final_path, index=False)
            print(f"Final results saved to: {final_path}")
            self.logger.debug(f"Final results saved to: {final_path}")
        
        # Save epoch results (combined)
        if self.epoch_results_logs:
            epoch_df = pd.DataFrame(self.epoch_results_logs)
            epoch_path = os.path.join(self.exp_log_dir, 'epoch_results_combined.csv')
            epoch_df.to_csv(epoch_path, index=False)
            print(f"Combined epoch results saved to: {epoch_path}")
            self.logger.debug(f"Combined epoch results saved to: {epoch_path}")
        
        # Check if files were actually created
        csv_files = [f for f in os.listdir(self.exp_log_dir) if f.endswith('.csv')]
        print(f"CSV files in directory: {csv_files}")

    def train(self):
        run_name = f"{self.run_description}"
        self.hparams = self.default_hparams
        # Logging
        self.exp_log_dir = os.path.join(self.save_dir, self.experiment_description, run_name)
        print(self.exp_log_dir)
        os.makedirs(self.exp_log_dir, exist_ok=True)

        scenarios = self.dataset_configs.scenarios  # return the scenarios given a specific dataset.
        df_a = pd.DataFrame(columns=['scenario','run_id','accuracy','f1','H-score'])
        self.trg_acc_list = []
        
        # Progress bar for overall training process
        total_iterations = len(scenarios) * self.num_runs
        overall_pbar = tqdm(total=total_iterations, desc='Overall Progress', position=0)
        
        for i in scenarios:
            src_id = i[0]
            trg_id = i[1]
            scenario_name = f"{src_id}_to_{trg_id}"
            
            for run_id in range(self.num_runs):  # specify number of consecutive runs
                # fixing random seed
                fix_randomness(run_id)

                # Logging
                self.logger, self.scenario_log_dir = starting_logs(self.dataset, self.da_method, self.exp_log_dir,
                                                                   src_id, trg_id, run_id)
                self.fpath = os.path.join(self.home_path, self.scenario_log_dir, 'backbone.pth')
                self.cpath = os.path.join(self.home_path, self.scenario_log_dir, 'classifier.pth')
                self.best_acc = 0
                
                # Load data
                self.load_data(src_id, trg_id)
                
                # get algorithm
                backbone_fe = get_backbone_class(self.backbone)
                if self.da_method == 'CausalOT':
                    algorithm = CausalOT(self.dataset_configs, self.hparams, self.device)
                else:
                    algorithm_class = get_algorithm_class(self.da_method)
                    algorithm = algorithm_class(backbone_fe, self.dataset_configs, self.hparams, self.device)
                algorithm.to(self.device)
                self.algorithm = algorithm
                
                # Log model information
                self.log_model_info(algorithm, scenario_name, run_id)
                
                # Average meters
                loss_avg_meters = collections.defaultdict(lambda: AverageMeter())

                # training..
                for epoch in range(1, self.hparams["num_epochs"] + 1):
                    epoch_start_time = time.time()
                    
                    joint_loaders = enumerate(zip(self.src_train_dl, self.trg_train_dl))
                    len_dataloader = min(len(self.src_train_dl), len(self.trg_train_dl))
                    algorithm.train()

                    # Progress bar for current epoch
                    pbar = tqdm(joint_loaders, total=len_dataloader, 
                               desc=f'Epoch {epoch}/{self.hparams["num_epochs"]}', 
                               leave=False)

                    for step, ((src_x, src_y), (trg_x, _)) in pbar:
                        src_x, src_y, trg_x = src_x.float().to(self.device), src_y.long().to(self.device), \
                                              trg_x.float().to(self.device)

                        if self.da_method in ["DANN", "CoDATS", "AdaMatch"]:
                            losses = algorithm.update(src_x, src_y, trg_x, step, epoch, len_dataloader)
                        else:
                            # print(f"!!!!!! shape of src_x is {src_x.shape} shape of src_y is {src_y.shape} shape of trg_x is {trg_x.shape}")
                            # print(f"Value of src_x={src_x}")
                            losses = algorithm.update(src_x, src_y, trg_x)

                        for key, val in losses.items():
                            loss_avg_meters[key].update(val, src_x.size(0))
                        
                        # Update progress bar with current loss info
                        if losses:
                            loss_str = f"Loss: {losses.get('total', 0):.4f}"
                            pbar.set_postfix_str(loss_str)

                    # Log memory usage at epoch level
                    self.log_memory_usage(epoch)
                    
                    # Calculate training time
                    epoch_time = time.time() - epoch_start_time
                    
                    # Evaluate and log
                    if self.da_method =='CausalOT':
                        acc, f1 = self.eval()
                    else:
                        acc, f1 = self.evaluate()
                    
                    # Log epoch results based on frequency control
                    if epoch % self.epoch_log_frequency == 0:
                        self.log_epoch_results(epoch, acc, f1, loss_avg_meters, scenario_name, run_id)
                    
                    # Log training progress
                    self.log_training_progress(epoch, loss_avg_meters, acc, f1, epoch_time, scenario_name, run_id)
                    
                    # Log evaluation results
                    self.log_evaluation_results(acc, f1, scenario_name, run_id, 'training')
                    
                    if f1>=self.best_acc:
                        self.best_acc = f1
                        print(f"New best F1: {self.best_acc:.4f}")
                        torch.save(self.algorithm.feature_extractor.state_dict(), self.fpath)
                        torch.save(self.algorithm.classifier.state_dict(), self.cpath)
                
                # Final evaluation
                if self.da_method != 'CausalOT':
                    acc, f1 = self.evaluate(final=True)
                else :
                    acc , f1 = self.eval(final=True)
                    
                self.log_evaluation_results(acc, f1, scenario_name, run_id, 'final')
                
                # Store final results
                final_result = {
                    'scenario': scenario_name,
                    'run_id': run_id,
                    'method': self.da_method,
                    'final_accuracy': acc,
                    'final_f1': f1,
                    'best_f1_during_training': self.best_acc,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                }
                self.final_results_logs.append(final_result)
                
                log = {'scenario':scenario_name,'run_id':run_id,'accuracy':acc,'f1':f1}
                df_a = pd.concat([df_a, pd.DataFrame([log])], ignore_index=True)
                
                # Save epoch results CSV for this scenario and run
                self.save_epoch_results_csv(scenario_name, run_id)
                
                # Update overall progress bar
                overall_pbar.update(1)
        
        # Close overall progress bar
        overall_pbar.close()
        
        # Calculate and log overall statistics
        mean_acc, std_acc, mean_f1, std_f1 = self.avg_result(df_a,'average_align.csv')
        log = {'scenario':'AVERAGE','run_id':std_acc,'accuracy':mean_f1,'f1':std_f1}
        df_a = pd.concat([df_a, pd.DataFrame([log])], ignore_index=True)
        print(df_a)
        path =  os.path.join(self.exp_log_dir, 'average_align.csv')
        df_a.to_csv(path,sep = ',')
        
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

    def visualize(self):
        feature_extractor = self.algorithm.feature_extractor.to(self.device)
        feature_extractor.eval()
        self.trg_pred_labels = np.array([])

        self.trg_true_labels = np.array([])
        self.trg_all_features = []
        self.src_true_labels = np.array([])
        self.src_all_features = []
        with torch.no_grad():
            # for data, labels in self.trg_test_dl:
            for data, labels in self.trg_train_dl:
                data = data.float().to(self.device)
                labels = labels.view((-1)).long().to(self.device)
                features = feature_extractor(data)
                self.trg_all_features.append(features.cpu().numpy())
                self.trg_true_labels = np.append(self.trg_true_labels, labels.data.cpu().numpy())
        
            
            for data, labels in self.src_train_dl:
                data = data.float().to(self.device)
                labels = labels.view((-1)).long().to(self.device)
                features = feature_extractor(data)
                self.src_all_features.append(features.cpu().numpy())
                self.src_true_labels = np.append(self.src_true_labels, labels.data.cpu().numpy())
            self.src_all_features = np.vstack(self.src_all_features)
            self.trg_all_features = np.vstack(self.trg_all_features)
        
    
    def evaluate(self, final=False):
        feature_extractor = self.algorithm.feature_extractor.to(self.device)
        classifier = self.algorithm.classifier.to(self.device)
        # self.algorithm.ema.apply_shadow()
        # # evaluate
        # self.algorithm.ema.restore()
        if final == True:
            feature_extractor.load_state_dict(torch.load(self.fpath))
            classifier.load_state_dict(torch.load(self.cpath))
        feature_extractor.eval()
        classifier.eval()

        total_loss_ = []

        self.trg_pred_labels = np.array([])
        self.trg_true_labels = np.array([])

        with torch.no_grad():
            # Progress bar for evaluation
            pbar = tqdm(self.trg_test_dl, desc='Evaluating', leave=False)
            for data, labels in pbar:
                data = data.float().to(self.device)
                labels = labels.view((-1)).long().to(self.device)

                # forward pass
                features = feature_extractor(data)
                predictions = classifier(features)

                # compute loss
                loss = F.cross_entropy(predictions, labels)
                total_loss_.append(loss.item())
                pred = predictions.detach().argmax(dim=1)  # get the index of the max log-probability

                self.trg_pred_labels = np.append(self.trg_pred_labels, pred.cpu().numpy())
                self.trg_true_labels = np.append(self.trg_true_labels, labels.data.cpu().numpy())
        accuracy = accuracy_score(self.trg_true_labels, self.trg_pred_labels)
        f1 = f1_score(self.trg_pred_labels, self.trg_true_labels, average="macro")
        return accuracy*100, f1

    def eval(self, final=False):
        feature_extractor = self.algorithm.feature_extractor.to(self.device)
        classifier = self.algorithm.classifier.to(self.device)
        if final == True:
            feature_extractor.load_state_dict(torch.load(self.fpath))
            classifier.load_state_dict(torch.load(self.cpath))
        feature_extractor.eval()
        classifier.eval()

        total_loss_ = []

        self.trg_pred_labels = np.array([])
        self.trg_true_labels = np.array([])

        with torch.no_grad():
            # Progress bar for CausalOT evaluation
            pbar = tqdm(self.trg_test_dl, desc='CausalOT Evaluating', leave=False)
            for data, labels in pbar:
                data = data.float().to(self.device)
                labels = labels.view((-1)).long().to(self.device)

                # forward pass
                features,_ = feature_extractor(data)
                predictions = classifier(features)

                # compute loss
                loss = F.cross_entropy(predictions, labels)
                total_loss_.append(loss.item())
                pred = predictions.detach().argmax(dim=1)  # get the index of the max log-probability

                self.trg_pred_labels = np.append(self.trg_pred_labels, pred.cpu().numpy())
                self.trg_true_labels = np.append(self.trg_true_labels, labels.data.cpu().numpy())
        accuracy = accuracy_score(self.trg_true_labels, self.trg_pred_labels)
        f1 = f1_score(self.trg_pred_labels, self.trg_true_labels,average="macro")
        return accuracy*100, f1

    def get_configs(self):
        dataset_class = get_dataset_class(self.dataset)
        hparams_class = get_hparams_class(self.dataset)
        return dataset_class(), hparams_class()

    def load_data(self, src_id, trg_id):
        self.src_train_dl, self.src_test_dl = data_generator(self.data_path, src_id, self.dataset_configs,
                                                             self.hparams)
        self.trg_train_dl, self.trg_test_dl = data_generator(self.data_path, trg_id, self.dataset_configs,
                                                             self.hparams)
        self.few_shot_dl = few_shot_data_generator(self.trg_test_dl , self.dataset_configs)

    def create_save_dir(self):
        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)

    def avg_result(self, df, name):
        # Ensure numeric columns are properly typed
        df['accuracy'] = pd.to_numeric(df['accuracy'], errors='coerce')
        df['f1'] = pd.to_numeric(df['f1'], errors='coerce')
        df['run_id'] = pd.to_numeric(df['run_id'], errors='coerce')
        
        # Convert scenario to string if it's a tuple
        if df['scenario'].dtype == 'object':
            df['scenario'] = df['scenario'].astype(str)
        
        # Filter out any rows with NaN values
        df_clean = df.dropna(subset=['accuracy', 'f1', 'run_id'])
        
        if df_clean.empty:
            print("Warning: No valid data found for averaging")
            return 0.0, 0.0, 0.0, 0.0
        
        # Calculate statistics
        mean_acc = df_clean.groupby('scenario', as_index=False, sort=False)['accuracy'].mean()
        mean_f1 = df_clean.groupby('scenario', as_index=False, sort=False)['f1'].mean()
        std_acc = df_clean.groupby('run_id', as_index=False, sort=False)['accuracy'].mean()
        std_f1 = df_clean.groupby('run_id', as_index=False, sort=False)['f1'].mean()
        
        # Handle empty results
        if mean_acc.empty or mean_f1.empty or std_acc.empty or std_f1.empty:
            print("Warning: Empty results from grouping operations")
            return 0.0, 0.0, 0.0, 0.0
        
        return mean_acc['accuracy'].mean(), std_acc['accuracy'].std(), mean_f1['f1'].mean(), std_f1['f1'].std()

    
        