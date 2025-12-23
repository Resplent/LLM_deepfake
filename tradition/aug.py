import PIL
import sys
import torch
from torch import imag
# sys.path.append('/home/lu/zct/face/face_illu/dataset')
from PIL import Image
from torch._C import device, wait
from torch.utils.data import Dataset
import numpy as np
# from albumentations.pytorch import ToTensorV2
from torchvision import transforms
import re
import os

from PIL.Image import ImagePointHandler
from numpy.core.fromnumeric import product, size
from numpy.core.numeric import ones, ones_like
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np
import types
from einops import rearrange
from torch.nn.modules.batchnorm import BatchNorm1d, BatchNorm2d
from torch.nn.modules.conv import Conv2d
import sys
from sklearn.metrics import roc_auc_score
import math
#from dataset.time_dataset import transforms_299,transforms_256,transforms_300,transforms_224
from PIL import Image
from torch._C import device
from torch.utils.data import Dataset
import torch
import numpy as np
import os
from tqdm import tqdm
import torchvision.models as models
import torch.nn.functional as F

import torch.optim as optim

class MyDataset_14(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 224):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs=[]
        #count=0
        #flag = False
        if 'FakeAV' in txt_path:
            for line in fh:
                line = line.rstrip()
                if line[-1] == '0':
                    imgs.append((line[:-2], 0))
                else:
                    imgs.append((line[:-2], 1))
        else:
            for line in fh:
                line = line.rstrip()
                words = line.split()
                imgs.append((words[0], int(words[1])))
        

        self.target_transform = {299:transforms_299,256:transforms_256,224:transforms_224,300:transforms_300}
        self.imgs = imgs
        assert sizes in [256,224,299,300]
        assert types in ['train','test','val']
        self.transform = self.target_transform[sizes][types]
        self.target_transform =self.target_transform
        self.phase = types
        
    def __getitem__(self, index):
        #fn= self.imgs[index]
        fn, label = self.imgs[index]
        img = Image.open(fn).convert('RGB')
        img = np.array(img)
        #img = strong_aug(0.5)(image = img)['image']
        
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.imgs)



class MyDataset_17(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs=[]
        #count=0
        #flag = False
        if 'FakeAV' in txt_path:
            for line in fh:
                line = line.rstrip()
                words = line.split()
                if line[-1] == '0':
                    imgs.append((line[:-2], 0))
                else:
                    imgs.append((line[:-2], 1))
        else:
            for line in fh:
                line = line.rstrip()
                words = line.split()
                imgs.append((words[0], int(words[1])))
        

        self.target_transform = {299:transforms_299,256:transforms_256,224:transforms_224,300:transforms_300}
        self.imgs = imgs
        assert sizes in [256,224,299,300]
        assert types in ['train','test','val']
        self.transform = self.target_transform[sizes][types]
        self.target_transform =self.target_transform
        self.phase = types
        
    def __getitem__(self, index):
        #fn= self.imgs[index]
        fn, label = self.imgs[index]
        name =os.path.split(fn)[0] #i.split()[0]
        name =os.path.split(name)[1]

        img = Image.open(fn).convert('RGB')
        img = np.array(img)
        #img = strong_aug(0.5)(image = img)['image']
        
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, label, name

    def __len__(self):
        return len(self.imgs)



epoches = 5
train = 1
test = 1
best_acc = 0
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES']="1"

    print(torch.cuda.is_available())
    Device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not os.path.exists(summary_path):
        os.makedirs(summary_path)

    train_dataset = MyDataset_14(txt_path="/home/lu/cxc/DeepFake/tradition/train.txt", types = 'train',sizes= image_size)
    test_dataset = MyDataset_17(txt_path="/home/lu/cxc/DeepFake/tradition/test.txt", types = 'test',sizes = image_size)
    #test_dataset1 = MyDataset_17(txt_path=test_list1, types = 'test',sizes = image_size)
    

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=False, num_workers=8)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True, drop_last=False, num_workers=8)
    #test_loader1 = torch.utils.data.DataLoader(test_dataset1, batch_size=batch_size//2, shuffle=True, drop_last=False, num_workers=8)
    
    train_dataset_size = len(train_dataset)
    test_dataset_size = len(test_dataset)
    print(train_dataset_size)
    print(test_dataset_size)
 


    #model = MAT()
    model = Xception()


    if continue_train:
        model.load_state_dict(torch.load(model_path))
        print("load done!")
    if Device == 'cuda':
        torch.backends.cudnn.benchmark=True
        model = model.cuda()
        model = nn.DataParallel(model,device_ids = [0])
    
    #loss_fn = Auxiliary_Loss_v2(8,728,2).cuda()
    loss_fn1 = nn.CrossEntropyLoss().cuda()
    #optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad,model.parameters()),lr=0.0001, betas=(0.9, 0.999))
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad,model.parameters()),lr=0.0001, betas=(0.9, 0.999)) #3.19
    scheduler1 = lr_scheduler.StepLR(optimizer, step_size=3,gamma=0.5)
    
    
    best_model_wts = model.state_dict()
    best_acc = 0.0
    iteration = 0
    
    print(time,'train:', train, 'test:', test, ' ==>' ,model_name, '\n', image_size, ' begin\n')
    
    if True:
        for epoch in range(epoches):
            print('Epoch {}/{}'.format(epoch+1, epoches))
            print('-'*10)

            if train:
                model.train()
                train_loss = 0.0
                train_loss_1 = 0.0
                train_corrects = 0.0
                for (image, labels) in tqdm(train_loader):
                    iter_loss = 0.0
                    iter_corrects = 0.0
                    image = image.cuda()
                    labels = labels.cuda()
                    optimizer.zero_grad(set_to_none=True)
            
                    output1= model(image)

                    ones = torch.ones(len(image)).cuda()
                    zeros = torch.zeros(len(image)).cuda()
                    
                    loss = loss_fn1(output1, labels)#+loss_fn(output2,output3,labels)[0]
                    _, preds = torch.max(output1.data, 1)
                    
                    loss.backward(retain_graph=True)
                    optimizer.step()

                    iter_loss = loss.data.item()
                    train_loss += iter_loss
                    iter_corrects = torch.sum(preds == labels.data).to(torch.float32)
                    train_corrects += iter_corrects
                    iteration += 1
                    if not (iteration % 3000):
                        print('iteration {} train loss: {:.6f} Acc: {:.6f}'.format(iteration, iter_loss / batch_size*2, iter_corrects / batch_size*2))
                    
                epoch_loss = train_loss /     train_dataset_size
                epoch_acc = train_corrects / train_dataset_size
                print('epoch train loss: {:.6f} Acc: {:.6f}'.format(epoch_loss, epoch_acc))
                with open('result/' + model_name + '_' + time + '.txt', 'a+') as file:
                    file.write('epoch: ' + str(epoch+1) + ' train loss: ' + str(epoch_loss) + ' train_acc: ' + str(epoch_acc) + '\n')



            if test:
                model.eval()
                label_dict = {}
                count_dict = {}
                roc_pre=[]
                roc_lab=[]
                with torch.no_grad():
                    test_loss = 0.0
                    test_corrects = 0.0
                    for (image, labels,name) in tqdm(test_loader):
                        image = image.cuda()
                        labels = labels.cuda()

                        for i in range(len(name)):
                            label_dict[name[i]] = labels[i]

                        output1 = model(image)
                        ones = torch.ones(len(image)).cuda()
                        zeros = torch.zeros(len(image)).cuda()
                        loss = loss_fn1(output1, labels)#+loss_fn(output2,output3,labels)[0]

                        _, preds = torch.max(output1.data, 1)
                        
                        softmax_out1 = torch.softmax(output1, dim=-1)
                        roc_pre.append(softmax_out1)
                        label_roc = labels.view(-1, 1)
                        label_roc = torch.cat((1 - label_roc, label_roc), dim=1)
                        roc_lab.append(label_roc)
                        '''
                        softmax_out = torch.softmax(outputs, dim=-1)
                        predstonp = softmax_out.cpu().numpy()
                        for i in range(len(name)):
                            if name[i] not in count_dict:
                                count_dict[name[i]] = torch.zeros(2)
                                count_dict[name[i]] += predstonp[i]
                            else:
                                count_dict[name[i]] += predstonp[i]

                        '''
                        predstonp = preds.cpu().numpy()
                        for i in range(len(name)):
                            if name[i] not in count_dict:
                                count_dict[name[i]] = torch.zeros(2)
                                count_dict[name[i]][predstonp[i]] += 1
                            else:
                                count_dict[name[i]][predstonp[i]] += 1
                    
                        test_loss += loss.data.item()
                        test_corrects += torch.sum(preds == labels.data).to(torch.float32)
                    epoch_loss = test_loss / test_dataset_size
                    epoch_acc = test_corrects / (test_dataset_size)
                    print('epoch test loss: {:.4f} Acc: {:.4f}'.format(epoch_loss, epoch_acc))
                    with open('result/' + model_name + '_' + time + '.txt', 'a+') as file:
                        file.write('epoch:' + str(epoch+1) + ' test loss: ' + str(epoch_loss) + ' test_acc: ' + str(epoch_acc) + '\n')
                    

                    epoch_auc = roc_auc_score(torch.cat(roc_lab, dim=0).cpu().data, torch.cat(roc_pre, dim=0).cpu().data)
                    print('epoch_auc:', epoch_auc)
                    with open('result/' + model_name + '_' + time + '.txt', 'a+') as file:
                        file.write('epoch:' + str(epoch+1) + 'epoch_auc:' + str(epoch_auc) + '\n')

                    
                    # if video_level:
                    #     pre = []
                    #     lab = []
                    #     length = len(label_dict)
                    #     for value in label_dict.values():
                    #         temp = value.unsqueeze(0)
                    #         lab.append(temp)

                    #     for value in count_dict.values():
                    #         temp = value.unsqueeze(0)
                    #         pre.append(temp)

                    #     lab = torch.cat(lab, dim=0).cpu()
                    #     pre = torch.cat(pre, dim=0).cpu()
                    #     _, index = torch.max(pre, dim=1)
                    #     iter_corrects = torch.sum(index == lab).to(torch.float32)
                    #     print(iter_corrects)
                    #     print(length)
                    #     print('video_level_acc:', iter_corrects / length)
                    #     with open('result/' + model_name + '_' + time + '.txt', 'a+') as file:
                    #         file.write('epoch:' + str(epoch+1) + 'video_epoch_acc:' + str(iter_corrects / length) + '\n')

                    #     lab_roc = lab.view(-1, 1)
                    #     lab_roc = torch.cat((1 - lab_roc, lab_roc), dim=1)
                    #     pre_roc = torch.softmax(pre, dim=-1)
                    #     video_auc = roc_auc_score(lab_roc.cpu().data, pre_roc.cpu().data)
                    #     print('video_level_auc:', video_auc)
                    #     with open('result/' + model_name + '_' + time + '.txt', 'a+') as file:
                    #         file.write('epoch:' + str(epoch+1) + 'video_epoch_auc:' + str(video_auc) + '\n')
                
                
                    
            scheduler1.step()
        
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()
                torch.save(model.module.state_dict(), os.path.join(summary_path, str(epoch) + '_' + model_name+'.pkl'))
            print('Best test Acc: {:.4f}'.format(best_acc))