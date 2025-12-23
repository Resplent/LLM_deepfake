import PIL
import sys
import torch
from torch import imag
sys.path.append('/home/lu/zct/face/face_illu/dataset')
from albumentations import (
    HorizontalFlip, Perspective, ShiftScaleRotate, CLAHE, RandomRotate90,
    Transpose, ShiftScaleRotate, Blur, OpticalDistortion, GridDistortion, HueSaturationValue,
    GaussNoise, GaussNoise, MotionBlur, MedianBlur, PiecewiseAffine,
    Sharpen, Emboss, RandomBrightnessContrast, Flip, OneOf, Compose,ReplayCompose
)
from PIL import Image
from torch._C import device, wait
from torch.utils.data import Dataset
import numpy as np
from albumentations.pytorch import ToTensorV2
def strong_aug(p=0.5):
    return Compose([
        
        OneOf([
            RandomRotate90(),
            Flip(),
            Transpose()],p=0.2),
        OneOf([
            GaussNoise(),
            GaussNoise(),
        ], p=0.2),
        OneOf([
            MotionBlur(p=0.2),
            MedianBlur(blur_limit=3, p=0.1),
            Blur(blur_limit=3, p=0.1),
        ], p=0.2),
        ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.2),
        OneOf([
            OpticalDistortion(p=0.3),
            GridDistortion(p=0.1),
            PiecewiseAffine(p=0.3),
        ], p=0.2),
        OneOf([
            Sharpen(),
            Emboss(),
            RandomBrightnessContrast(),
        ], p=0.3),
        HueSaturationValue(p=0.3),
    ],p=p)
def strong_aug2(p=0.5):
    return ReplayCompose([
        
        OneOf([
            RandomRotate90(),
            Flip(),
            Transpose()],p=0.2),
        OneOf([
            GaussNoise(),
            GaussNoise(),
        ], p=0.2),
        OneOf([
            MotionBlur(p=0.2),
            MedianBlur(blur_limit=3, p=0.1),
            Blur(blur_limit=3, p=0.1),
        ], p=0.2),
        ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.2),
        OneOf([
            OpticalDistortion(p=0.3),
            GridDistortion(p=0.1),
            PiecewiseAffine(p=0.3),
        ], p=0.2),
        OneOf([
            Sharpen(),
            Emboss(),
            RandomBrightnessContrast(),
        ], p=0.3),
    ],p=p)
image = np.ones((300, 300, 3), dtype=np.uint8)
mask = np.ones((300, 300), dtype=np.uint8)
whatever_data = "my name"
augmentation = strong_aug()#p=0.9)
data = {"image": image, "mask": mask, "whatever_data": whatever_data, "additional": "hello"}
augmented = augmentation(**data)
image, mask, whatever_data, additional = augmented["image"], augmented["mask"], augmented["whatever_data"], augmented["additional"]
from time_dataset import transforms_299,transforms_224,transforms_256,transforms_300
import cv2 as cv
import sys

class MyDataset(Dataset):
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
        img = np.array(img)
        img = strong_aug(0.5)(image = img)['image']
        #cv.imshow('a',img)
        #cv.waitKey(10)
        #print(img)
        img = Image.fromarray(img)
        #print(img)
        #print(img)
        #R,_,_ = PIE(np.array(transforms.CenterCrop((256, 256))(img)))
        if self.transform is not None:
            img = self.transform(img)
        #R = transforms.ToTensor()(R)
        return img, label
    def __len__(self):
        return len(self.imgs)




class MyDataset_15(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256,lens=2):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs=[]
        count=0
        flag = False
        for line in fh:
            if count%lens==0:
                flag=True
                num=1
                imags=[]
            
            if flag and num<=lens:
                line = line.rstrip()
                words = line.split()
                imags.append((words[0], int(words[1])))
                num+=1

            if num>lens:
                flag=False
                imgs.append(imags)
                num=1

            count+=1

        self.target_transform = {299:transforms_299,256:transforms_256,224:transforms_224,300:transforms_300}
        self.imgs = imgs
        assert sizes in [256,224,299,300]
        assert types in ['train','test','val']
        self.transform = self.target_transform[sizes][types]
        self.target_transform =self.target_transform
        self.phase = types
        
    def __getitem__(self, index):
        fn= self.imgs[index]
        #print(fn)
        imags=[]
        pp = None
        #imgs = []
        #如果需要数据增强，打开这个地方
        if self.phase == 'train':
            aug = strong_aug2()#0.5)

        for i,k in fn:
            label = k
            try:
                img = Image.open(i).convert('RGB')

                
                if self.phase =='train':
                    img = np.array(img)
                    if not pp:
                        pp = aug(image = img)
                    img =  A.ReplayCompose.replay(pp['replay'],image = img)['image']
                    img = Image.fromarray(img)
                    #img = torch.Tensor(img)
                
                if self.transform is not None:
                    img = self.transform(img)
                    #print("yes")
                
            except:
                print(i)
                img = torch.abs(torch.randn(3,256,256))
                
            imags.append(img)
        #R = transforms.ToTensor()(R)
        imags = torch.stack(imags,dim=0)

        return imags, label

    def __len__(self):
        return len(self.imgs)




class MyDataset_14(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs=[]
        #count=0
        #flag = False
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


class MyDataset_16(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256,lens=2):
        super().__init__()
        fh = open(txt_path, 'r')
        imgs=[]
        count=0
        flag = False
        for line in fh:
            if count%lens==0:
                flag=True
                num=1
                imags=[]
            
            if flag and num<=lens:
                line = line.rstrip()
                words = line.split()
                imags.append((words[0], int(words[1])))
                num+=1

            if num>lens:
                flag=False
                imgs.append(imags)
                num=1

            count+=1

        self.target_transform = {299:transforms_299,256:transforms_256,224:transforms_224,300:transforms_300}
        self.imgs = imgs
        assert sizes in [256,224,299,300]
        assert types in ['train','test','val']
        self.transform = self.target_transform[sizes][types]
        self.target_transform =self.target_transform
        self.phase = types
        
    def __getitem__(self, index):
        fn= self.imgs[index]
        imags=[]
        labels=[]
        pp = None
        #imgs = []
        #如果需要数据增强，打开这个地方
        if self.phase == 'train':
            aug = strong_aug2()#0.5)

        for i,k in fn:

            name =os.path.split(i)[0] #i.split()[0]
            name =os.path.split(name)[1]
            #print(name)
            label = k
            labels.append(k)
            try:
                img = Image.open(i).convert('RGB')
                if self.phase =='train':
                    img = np.array(img)
                    if not pp:
                        pp = aug(image = img)
                    img =  A.ReplayCompose.replay(pp['replay'],image = img)['image']
                    img = Image.fromarray(img)

                if self.transform is not None:
                    img = self.transform(img)
            
            except:
                print(i)

            imags.append(img)
        #R = transforms.ToTensor()(R)
        imags = torch.stack(imags,dim=0)

        return imags, label,name

    def __len__(self):
        return len(self.imgs)







import os
import albumentations as A
class time_MyDataset(Dataset):
    def __init__(self, txt_path,types = 'train',sizes = 256,lens = 4,snum=5):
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
        self.lens = lens
        self.snum = snum
        self.phase = types
    def __getitem__(self, index):
        fn, label = self.imgs[index]
        pps = fn.split('/')
        nn = pps[-1].split('.')[0]
        wei = '.'+pps[-1].split('.')[1]
        num = int(nn)
        pics =  '/'.join(pps[:-1])
        pp = None
        imgs = []
        #如果需要数据增强，打开这个地方
        if self.phase == 'train':
            aug = strong_aug2()#0.5)
        for i in range(self.lens):
            p = len(nn)
            
            this = str(num)
            this = '0'*(p-len(this))+this+wei
            try:
                fn1 = os.path.join(pics,this)
                
                img = Image.open(fn1).convert('RGB')
                if self.phase =='train':
                    img = np.array(img)
                    if not pp:
                        pp = aug(image = img)
                    img =  A.ReplayCompose.replay(pp['replay'],image = img)['image']
                    img = Image.fromarray(img)
                if self.transform is not None:
                    img = self.transform(img)
                    
                imgs.append(img)
                num += self.snum
            except:
                print(fn)
        imgs = torch.stack(imgs,dim=0)
        #print(imgs.shape)
        return imgs, label
    def __len__(self):
        return len(self.imgs)
if __name__ =='__main__':
    
    

    from tqdm import tqdm
    import torch
    batch_size = 96
    image_size=256
    ptrain_list ='/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_train.txt'
    ptest_list = '/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_test.txt'
    pval_list = '/home/lu/zkm/face_illu/dataset/DeepfakesFF++_skip15_val.txt'   
    ptrain_dataset =MyDataset(txt_path=ptrain_list, types = 'train',sizes= image_size)
    ptest_dataset = MyDataset(txt_path=ptest_list, types = 'test',sizes = image_size)
    pval_dataset = MyDataset(txt_path=pval_list, types = 'val',sizes = image_size)
    ptrain_loader = torch.utils.data.DataLoader(ptrain_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    ptest_loader = torch.utils.data.DataLoader(ptest_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    pval_loader = torch.utils.data.DataLoader(pval_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=8)
    ptrain_dataset_size = len(ptrain_dataset)
    ptest_dataset_size = len(ptest_dataset)
    pval_dataset_size =len(pval_dataset)
    for (image, labels) in tqdm(ptrain_loader):
        
        continue