def get_dataset_class(dataset_name):
    """Return the algorithm class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


class HAR():
    def __init__(self):
        super(HAR, self)
        # self.scenarios = [("2", "11"), ("6", "23"),("7", "13"),("9", "18"),("12", "16"),\
            # ("18", "19"),  ("18", "21"), ("20", "6"),("23", "13"),("24", "12")]
        self.scenarios = [("2", "11"), ("6", "23"),("7", "13"),("9", "18"),("12", "16"),\
            ("18", "27"),  ("20", "5"), ("24", "8"),("28", "27"),("30", "20")]
        self.class_names = ['walk', 'upstairs', 'downstairs', 'sit', 'stand', 'lie']
        self.sequence_len = 128
        self.shuffle = True
        self.drop_last = True
        self.normalize = True

        # model configs
        self.input_channels = 9
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.5
        self.num_classes = 6
        self.fourier_modes = 64
        self.out_dim = 256
        # CNN and RESNET features
        
        self.mid_channels = 64
        self.final_out_channels = 128
        self.features_len = 1

        # TCN features
        self.tcn_layers = [75, 150]
        self.tcn_final_out_channles = self.tcn_layers[-1]
        self.tcn_kernel_size = 17
        self.tcn_dropout = 0.0

        # lstm features
        self.lstm_hid = 128
        self.lstm_n_layers = 1
        self.lstm_bid = False

        # discriminator
        self.disc_hid_dim = 64
        self.hidden_dim = 500
        self.DSKN_disc_hid = 128
        
class HMDB_UCF_small(object):
    def __init__(self):
        super(HMDB_UCF_small, self).__init__()
        # Scenarios for domain adaptation: (source_domain_id, target_domain_id)
        self.scenarios = [("ucf101", "hmdb51"), ("hmdb51", "ucf101")]
        self.class_names = ['golf', 'pullup', 'ride_bike', 'ride_horse', 'shoot_ball']
        self.num_classes = 5
        self.sequence_len = 5 # Corresponds to num_segments in ta3n
        self.shuffle = True
        self.drop_last = True
        self.normalize = False # Features are already normalized

        # --- Model Configs ---
        # Feature dimension from ta3n's ResNet101 is 2048
        self.input_channels = 2048
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.5
        
        # Adjust these based on your model architecture needs in causal_ot
        self.mid_channels = 64
        self.final_out_channels = 128
        self.features_len = 1
        self.out_dim = 134
        self.fourier_modes = 3


class HMDB_UCF_full(object):
    def __init__(self):
        super(HMDB_UCF_full, self).__init__()
        self.scenarios = [("ucf101", "hmdb51"), ("hmdb51", "ucf101")]
        self.class_names = ['climb', 'fencing', 'golf', 'kick_ball', 'pullup', 'punch', 'pushup', 'ride_bike', 'ride_horse', 'shoot_ball', 'shoot_bow', 'walk']
        self.num_classes = 12
        self.sequence_len = 5 # Corresponds to num_segments in ta3n
        self.shuffle = True
        self.drop_last = True
        self.normalize = False

        # --- Model Configs ---
        self.input_channels = 2048
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.5

        self.mid_channels = 64
        self.final_out_channels = 128
        self.features_len = 1
        self.out_dim = 134
        self.fourier_modes = 16

class EEG():
    def __init__(self):
        super(EEG, self).__init__()
        # data parameters
        self.num_classes = 5
        self.class_names = ['W', 'N1', 'N2', 'N3', 'REM']
        self.sequence_len = 3000
        self.scenarios = [("0", "11"), ("2", "5"), ("12", "5"), ("7", "18"), ("16", "1"), ("9", "14"),\
            ("4", "12"),("10", "7"),("6", "3"),("8", "10")]
        self.shuffle = True
        self.drop_last = True
        self.normalize = True

        # model configs
        self.input_channels = 1
        self.kernel_size = 25
        self.stride = 6
        self.dropout = 0.2

        # features
        self.mid_channels = 32
        self.final_out_channels = 128
        self.features_len = 1
        self.fourier_modes = 300
        self.out_dim = 256
        # TCN features
        self.tcn_layers = [32,64]
        self.tcn_final_out_channles = self.tcn_layers[-1]
        self.tcn_kernel_size = 15 # 25
        self.tcn_dropout = 0.0

        # lstm features
        self.lstm_hid = 128
        self.lstm_n_layers = 1
        self.lstm_bid = False

        # discriminator
        self.DSKN_disc_hid = 128
        self.hidden_dim = 500
        self.disc_hid_dim = 100


class WISDM(object):
    def __init__(self):
        super(WISDM, self).__init__()
        self.class_names = ['walk', 'jog', 'sit', 'stand', 'upstairs', 'downstairs']
        self.sequence_len = 128
        # Closed Set DA
        # self.scenarios = [("2", "32"), ("4", "15"),("7", "30"),('12','7'), ('12','19'),('18','20'),\
        #                   ('20','30'), ("21", "31"),("25", "29"), ('26','2')]
        self.scenarios = [("7" , "18") , ("20" , "30")  , ("6" , "19") , ("2" , "11") , ("33" , "12") , ("28" , "4")]
        # self.scenarios = [("7" , "18") , ("20" , "30") , ("35" , "31") , ("17" , "23") , ("6" , "19") , ("2" , "11") , ("33" , "12") , ("5" , "26") , ("28" , "4") , ("23" , "32")]
        self.num_classes = 6
        self.shuffle = True
        self.drop_last = False
        self.normalize = True

        # model configs
        self.input_channels = 3
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.5
        self.num_classes = 6
        self.width = 64  # for FNN
        self.fourier_modes = 64
        # features
        self.mid_channels = 64
        self.final_out_channels = 128
        self.out_dim = 256
        self.features_len = 1

        # TCN features
        self.tcn_layers = [75,150,300]
        self.tcn_final_out_channles = self.tcn_layers[-1]
        self.tcn_kernel_size = 17
        self.tcn_dropout = 0.0

        # lstm features
        self.lstm_hid = 128
        self.lstm_n_layers = 1
        self.lstm_bid = False

        # discriminator
        self.disc_hid_dim = 64
        self.DSKN_disc_hid = 128
        self.hidden_dim = 500




class HHAR_SA(object):  ## HHAR dataset, SAMSUNG device.
    def __init__(self):
        super(HHAR_SA, self).__init__()
        self.sequence_len = 128
        # self.scenarios = [("0", "2"), ("1", "6"),("2", "4"),("4", "0"),("4", "5"),\
        #     ("5", "1"),("5", "2"),("7", "2"),("7", "5"),("8", "4")]

        self.scenarios = [("0", "6"), ("1", "6"),("2", "7"),("3", "8"),("4", "5"),\
            ("5", "0"),("6", "1"),("7", "4"),("8", "3"),("0", "2")]

        self.class_names = ['bike', 'sit', 'stand', 'walk', 'stairs_up', 'stairs_down']
        self.num_classes = 6
        self.shuffle = True
        self.drop_last = True
        self.normalize = True
        self.fourier_modes = 32
        # model configs
        self.input_channels = 3
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.5

        # features
        self.mid_channels = 64 * 2
        self.final_out_channels = 128
        self.features_len = 1
        self.out_dim = 128

        # TCN features
        self.tcn_layers = [75,150]
        self.tcn_final_out_channles = self.tcn_layers[-1]
        self.tcn_kernel_size = 17
        self.tcn_dropout = 0.0

        # lstm features
        self.lstm_hid = 128
        self.lstm_n_layers = 1
        self.lstm_bid = False

        # discriminator
        self.disc_hid_dim = 64
        self.DSKN_disc_hid = 128
        self.hidden_dim = 500

class Boiler(object):
    def __init__(self):
        super(Boiler, self).__init__()
        self.class_names = ['0','1']
        self.sequence_len = 6
        self.scenarios = [("1", "2"),("1", "3"),("2", "3")]
        self.num_classes = 2
        self.sequence_len = 6
        self.shuffle = True
        self.drop_last = True
        self.normalize = True

        # model configs
        self.input_channels = 20
        self.kernel_size = 5
        self.stride = 1
        self.dropout = 0.2

        # features
        self.mid_channels = 32
        self.final_out_channels = 64
        self.features_len = 1

        # TCN features
        self.tcn_layers = [32,64]
        self.tcn_final_out_channles = self.tcn_layers[-1]
        self.tcn_kernel_size = 15# 25
        self.tcn_dropout = 0.0

        # lstm features
        self.lstm_hid = 128
        self.lstm_n_layers = 1
        self.lstm_bid = False

        # discriminator
        self.DSKN_disc_hid = 128
        self.hidden_dim = 500
        self.disc_hid_dim = 100