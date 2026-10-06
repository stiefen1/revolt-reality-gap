import pickle
import matplotlib.pyplot as plt


with open('loss_tracker2.pkl', 'rb') as file:
    loss = pickle.load(file)

print(loss)
plt.figure()
plt.plot(loss)
plt.show()
