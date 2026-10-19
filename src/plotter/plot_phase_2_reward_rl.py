import pickle
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

path = "logger/phase2/testing/1792414053/progress.csv"
df = pd.read_csv(path)
print(df.columns)
fig1, ax1 = plt.subplots()
ax1.plot(df["rollout/ep_rew_mean"])
fig1.suptitle("ep_rew_mean")

fig2, ax2 = plt.subplots()
ax2.plot(df["train/actor_loss"])
fig2.suptitle("actor_loss")

fig3, ax3 = plt.subplots()
ax3.plot(df["train/critic_loss"])
fig3.suptitle("critic_loss")

fig4, ax4 = plt.subplots()
ax4.plot(df["train/ent_coef_loss"])
fig4.suptitle("ent_coef_loss")

fig5, ax5 = plt.subplots()
ax5.plot(df["train/ent_coef"])
fig5.suptitle("ent_coef")

plt.show()