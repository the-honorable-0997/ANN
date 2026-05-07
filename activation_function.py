import numpy as np
import matplotlib.pyplot as plt

x=np.linspace(-10,10,200)

# sigmoid
y1=[]
for i in x:
    y1.append(1/(1+np.exp(-i)))

# relu
y2=[]
for i in x:
    if i>0:
        y2.append(i)
    else:
        y2.append(0)

# tanh
y3=[]
for i in x:
    y3.append(np.tanh(i))

# leaky relu (random alpha lol)
alpha=0.01
y4=[]
for i in x:
    if i>=0:
        y4.append(i)
    else:
        y4.append(alpha*i)

plt.figure()

plt.subplot(2,2,1)
plt.plot(x,y1)
plt.title("sigmoid")

plt.subplot(2,2,2)
plt.plot(x,y2)
plt.title("relu")

plt.subplot(2,2,3)
plt.plot(x,y3)
plt.title("tanh")

plt.subplot(2,2,4)
plt.plot(x,y4)
plt.title("leaky relu")

plt.show()