import pickle

  
  

d = {}


with open("models/benchmark/benchmark_test_6/benchmark/vessel_params_vanilla_only_14.pkl", "rb") as file:
    t = pickle.load(file)
    d = d | t

  

#print(d)

stuff = d["vanilla"]
d2 = {"vanilla":[]}

for (l, date) in stuff:
    d = date.split("_")
    print(date)
    if(d[2] == '10'): 
        print("continuing")
        continue
    d2["vanilla"].append((l, date))

  

try:
    geeky_file = open('models/benchmark/benchmark_test_6/benchmark/vessel_params_vanilla_only_14_2.pkl', 'wb')
    pickle.dump(d2, geeky_file)
    geeky_file.close()

  

except:
    print("Something went wrong")