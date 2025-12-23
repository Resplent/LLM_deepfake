
from PIL import Image
from torch._C import device
from torch.utils.data import Dataset
import os
import random
from facenet_pytorch import MTCNN
import torch
"""
Author: Andreas Rössler
"""
from torchvision import transforms
transforms_299 = {
    'train': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
    'test': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_300 = {
    'train': transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
    'test': transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_256 = {
    'train': transforms.Compose([
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()]),
    'test': transforms.Compose([
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()
        #transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_224 = {
    'train': transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()#,
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'test': transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()#,
        #transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_299t = {
    'train': transforms.Compose([
        transforms.RandomRotation(degrees=(10, 270)),
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
    'test': transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_300t = {
    'train': transforms.Compose([
        transforms.RandomRotation(degrees=(10, 270)),
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
    'test': transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_256t = {
    'train': transforms.Compose([
        transforms.RandomRotation(degrees=(10, 270)),
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()]),
    'test': transforms.Compose([
        transforms.CenterCrop((256, 256)),
        transforms.ToTensor()
        #transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
transforms_224t = {
    'train': transforms.Compose([
        transforms.RandomRotation(degrees=(10, 270)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'val': transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()#,
        #transforms.Normalize([0.5]*3, [0.5]*3)
    ]),
    'test': transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor()#,
        #transforms.Normalize([0.5] * 3, [0.5] * 3)
    ]),
}
#take two picture during every 10 frams
class time_MyDataset(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256,lens = 3,snum=1):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs = []
        for line in fh:
            line = line.rstrip()
            words = line.split()
            print(words)
            imgs.append((words[0], int(words[1])))
        self.target_transform = {299:transforms_299,256:transforms_256,224:transforms_224,300:transforms_300}
        self.imgs = imgs
        assert sizes in [256,224,299,300]
        assert types in ['train','test','val']
        self.transform = self.target_transform[sizes][types]
        self.target_transform =self.target_transform
        self.lens = lens
        self.snum = snum
    def __getitem__(self, index):
        fn, label = self.imgs[index]
        pps = fn.split('/')
        nn = pps[-1].split('.')[0]
        wei = '.'+pps[-1].split('.')[1]
        num = int(nn)
        pics =  '/'.join(pps[:-1])
      
        imgs = []
        for i in range(self.lens):
            p = len(nn)

            this = str(num)
            this = '0'*(p-len(this))+this+wei
            try:
                fn1 = os.path.join(pics,this)
                #print(fn1)
                img = Image.open(fn1).convert('RGB')
                if self.transform is not None:
                    img = self.transform(img)
                imgs.append(img)
                num += self.snum
            except:
                print(fn)
    
        imgs = torch.stack(imgs,dim=0)
        
        return imgs, label
    def __len__(self):
        return len(self.imgs)

class time_MyDataset_ref(Dataset):
    def __init__(self, txt_path,ref_path,types = 'train',sizes = 256):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs = []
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
        self.ref_path = ref_path
    def __getitem__(self, index):
        fn, label = self.imgs[index]
        pics =  [p for p in os.listdir(fn) if '_' not in p]
        ims = sorted(pics,key = lambda x: int(x.split('.')[0]))
        c = fn.split('/')[6:]
        imgs = []
        rr = self.ref_path + '/'.join(c)
        for p in ims:
            fn1 = os.path.join(fn,p)
            img = Image.open(fn1).convert('RGB')
            rf = os.path.join(rr,p)
            ref = Image.open(rf).convert('RGB')
            if self.transform is not None:
                img = self.transform(img)
                ref = self.transform(ref)
            imgs.append(torch.stack([img,ref],dim=-1))
        imgs = torch.stack(imgs,dim=0)

        return img, label
    def __len__(self):
        return len(self.imgs)
import sys
sys.path.append("/home/lu/zkm/face_illu/")
#from /home/lu/zkm/face_illu/face import face
#from pie import PIE
import numpy as np
class MyDataset2(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs = []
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

    def __getitem__(self, index):
        fn, label = self.imgs[index]
        img = Image.open(fn).convert('RGB')
        R,_,_ = PIE(np.array(transforms.CenterCrop((256, 256))(img)))
        if self.transform is not None:
            img = self.transform(img)
        R = transforms.ToTensor()(R)
        return torch.stack([img,R],dim=-1), label
    def __len__(self):
        return len(self.imgs)
import imageio
from tqdm import tqdm
if __name__ == '__main__':
    import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
#from models import model_selection
import datetime
#from dataset.time_dataset import time_MyDataset
#from inception import InceptionResnetV1
#from time_model_v1 import Xception,anxe as Xception2,myloss as myloss2
#os.environ['CUDA_VISIBLE_DEVICES']="1"
image_size = 256
'''
train_list ='/home/lu/zkm/face_illu/dataset/Deepfakes_FF++_clip_c40_10_train.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_train.txt'#'/home/lu/zkm/face_illu/dataset/celeb_df_skip15_train.txt'
test_list = '/home/lu/zkm/face_illu/dataset/Deepfakes_FF++_clip_c40_10_test.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_test.txt'#'/home/lu/zkm/face_illu/dataset/celeb_df_skip15_test.txt'#
val_list = '/home/lu/zkm/face_illu/dataset/Deepfakes_FF++_clip_c40_10_val.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_val.txt'
'''

train_list ='/home/lu/zct/face/face_illu/dataset/1_Deepfakes_FF++_clip_c40_10_train.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_train.txt'#'/home/lu/zkm/face_illu/dataset/celeb_df_skip15_train.txt'
test_list = '/home/lu/zct/face/face_illu/dataset/1_Deepfakes_FF++_clip_c40_10_test.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_test.txt'#'/home/lu/zkm/face_illu/dataset/celeb_df_skip15_test.txt'#
val_list = '/home/lu/zct/face/face_illu/dataset/1_Deepfakes_FF++_clip_c40_10_val.txt'#/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_val.txt'

batch_size =28
continue_train = 0
#os.environ['CUDA_VISIBLE_DEVICES']="0,1,2,3"
model_name = 'test_model'
#model_path = '/home/sysu-a403/zkm/deepfake/dataset/celeb_df_ky_'+ model_name+'.pkl'
epoches =30
train = 1
test = 1
val = 1
#output_path = os.path.join('/home/sysu-a403/zkm/deepfake/output', model_name)
time = datetime.datetime.now().strftime('%Y-%m-%d%H:%M:%S')
summary_path = os.path.join('/home/lu/zkm/face_illu/summary',model_name)
model_path = os.path.join(summary_path, model_name+'.pkl')
if __name__ == '__main__':
    Device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not os.path.exists(summary_path):
        os.makedirs(summary_path)
    train_dataset =time_MyDataset(txt_path=train_list, types = 'train',sizes= image_size,lens =2,snum=5)
    test_dataset = time_MyDataset(txt_path=test_list, types = 'test',sizes = image_size,lens = 2,snum=5)
    val_dataset = time_MyDataset(txt_path=val_list, types = 'val',sizes = image_size,lens = 2,snum=5)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    train_dataset_size = len(train_dataset)
    test_dataset_size = len(test_dataset)
    val_dataset_size =len(val_dataset)
    i=0
    for image,label in train_loader:
        if i>10:
            break
        i+=1
        #continue
    '''
    if not os.path.exists('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40'):
        os.makedirs('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40')
    ori = '/home/lu/Documents/Disk1/Data/FF++_skip15/c40'
    #for p1 in tqdm(os.listdir(ori)):
    #    p2 = os.path.join(ori,p1)

    p2 = ori
    for type in os.listdir(p2):
        p3 = os.path.join(p2,type)
        if 'fake' in type:
            for method in os.listdir(p3):
                p4 = os.path.join(p3,method)
                #print(p2,p3,p4)
                for per in tqdm(os.listdir(p4)):
                    pp = os.path.join(p4,per)
                    if not os.path.exists('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+method+'/'+per+'/'+pic):
                        os.makedirs('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+method+'/'+per+'/'+pic)
                    for pic in os.listdir(pp):
                        img = imageio.imread(os.path.join(pp,pic))
                        R,_,_ = PIE(img)
                        path = pic.split('/')
                        imageio.imwrite('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+method+'/'+per+'/'+pic,R)
        else:
            for per in tqdm(os.listdir(p3)):
                pp = os.path.join(p3,per)
                if not os.path.exists('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+per):
                    os.makedirs('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+per)
                for pic in os.listdir(pp):
                    
                    img = imageio.imread(os.path.join(pp,pic))
                    R,_,_ = PIE(img)
                    path = pic.split('/')
                    imageio.imwrite('/home/lu/Documents/Disk3/Reflect/FF++_skip15/c40/'+type+'/'+per+'/'+pic,R)'''