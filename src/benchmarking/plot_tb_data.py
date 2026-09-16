from packaging import version

import pandas as pd
from matplotlib import pyplot as plt
#import seaborn as sns
from scipy import stats
import tensorboard as tb
from tensorboard.backend.event_processing import event_accumulator
 
major_ver, minor_ver, _ = version.parse(tb.__version__).release
assert major_ver >= 2 and minor_ver >= 3, \
    "This notebook requires TensorBoard 2.3 or later."
print("TensorBoard version: ", tb.__version__)

path_to_tb_folder = "tb_logs/experiment_16_sept/tb_logs/"

ea = event_accumulator.EventAccumulator('tb_logs/experiment_16_sept/tb_logs/adaptive_big_mama/adaptive_big_mama__learning_rate=0.004__latent_space_dim=4_1/events.out.tfevents.1789486194.idun-11-07.3988312.0',
  size_guidance={ # see below regarding this argument
      event_accumulator.COMPRESSED_HISTOGRAMS: 500,
      event_accumulator.IMAGES: 4,
      event_accumulator.AUDIO: 4,
      event_accumulator.SCALARS: 0,
      event_accumulator.HISTOGRAMS: 1,
})

print(ea.Scalars('rollout/ep_rew_mean'))


