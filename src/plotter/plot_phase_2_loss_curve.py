import pickle
import matplotlib.pyplot as plt


with open('logger/phase_2_loss.pkl', 'rb') as file:
    loss = pickle.load(file)


plt.figure()
plt.plot(loss)
plt.savefig("figures/phase_2_loss.png")
plt.show()

