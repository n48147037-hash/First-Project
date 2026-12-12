# First-Project
building a neural network to predict the lap time in sec in a competition
import pandas as pd 
df= pd.read_csv('racing_lap_times_numeric.csv')
x= df.drop('lap_time_sec',axis=1)
y= df['lap_time_sec']
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,random_state=42)
from keras import Sequential
from keras.layers import Dense
MLP= Sequential()
MLP.add(Dense(units=256,input_shape=[5],activation='relu'))
MLP.add(Dense(units=256,activation='relu'))
MLP.add(Dense(units=256,activation='relu'))
MLP.add(Dense(units=256,activation='relu'))
MLP.add(Dense(units=1))
MLP.compile(optimizer='adam',loss='mse')
h=MLP.fit(x_train,y_train,epochs=200,batch_size=64)
y_pred= MLP.predict(x_test)
from sklearn.metrics import r2_score
score=r2_score(y_test,y_pred)
print(f'score MLP{score:.4f}')
import matplotlib.pyplot as plt
plt.plot(h.history['loss'],label='training loss')
plt.xlabel('epoch')
plt.ylabel('error')
