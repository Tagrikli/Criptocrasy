from torch.utils.tensorboard import SummaryWriter


def setup_tensorboard(log_dir):
    return SummaryWriter(log_dir=log_dir)