import torch
import torch.nn as nn
import numpy
import pandas
import random
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

data_source = pandas.read_csv('I:\\JobShopLab\\MARL\\mnist_train.csv', header=None)
test_data = pandas.read_csv('I:\\JobShopLab\\MARL\\mnist_test.csv', header=None)


class Datas(Dataset):
    def __init__(self,data_source):
        self.data_df = data_source
    pass

    def __len__(self):
        return len(self.data_df)
    pass

    def __getitem__(self,index):
        self.label = self.data_df.iloc[index,0]
        target = torch.zeros((10))
        target[self.label] = 1.0

        self.img_val = self.data_df.iloc[index,1:].values.copy()
        n_img_val = torch.FloatTensor(self.img_val) / 255.0

        return n_img_val,target,self.label
    pass

    def plot_img(self,index):
        arr = self.data_df.iloc[index,1:].values.reshape(28,28)
        plt.title('label = ' + str(self.data_df.iloc[index,0]))
        plt.imshow(arr, cmap = 'gray',interpolation = 'none')
        plt.show()
    pass

pass

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(28*28,512),
            nn.Sigmoid(),
            nn.Linear(512,200),
            nn.Sigmoid(),
            nn.Linear(200, 10),
            nn.Sigmoid()
        )

        self.loss_func = nn.MSELoss()
        self.optim = torch.optim.SGD(self.parameters(),lr = 0.1)

        self.counter = 0
        self.progress = []

    pass

    def forward(self,inputs):
        return self.model(inputs)
    pass

    def train_step(self,inputs,targets):
        self.optim.zero_grad()
        outputs = self.forward(inputs)
        self.counter += 1
        loss = self.loss_func(outputs,targets)
        loss.backward()
        self.optim.step()
        if self.counter % 10 == 0:
            self.progress.append(loss.item())
        if self.counter % 10000 == 0:
            print('counter = ',self.counter)
    pass

    def plot_progress(self):
        # 将损失值列表转换成DataFrame，方便绘图  plot是调整图的风格
        df = pandas.DataFrame(self.progress, columns=['loss'])
        df.plot(ylim=(0.0, 1.0), figsize=(16, 8), alpha=0.1, marker='.', grid=True, yticks=(0.0, 0.25, 0.5))
        plt.title('Loss')
        plt.show()
    pass


train_data = Datas(data_source)
C = Classifier()
epoch = 3

for i in range(epoch):
    print('now epoch = ', i)
    for img_val, target, label in train_data:
        C.train_step(img_val, target)

C.plot_progress()

test_data = Datas(test_data)

img_val,target,label = test_data[19]
output = C.forward(img_val)
print("网络预测的 10 个得分:", output.detach().numpy())
print("网络最终猜测的数字:", output.argmax().item())





