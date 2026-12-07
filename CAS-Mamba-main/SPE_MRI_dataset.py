

import os
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image
import cv2
import glob


def imresize(arr, size, interp='bilinear', mode=None):
    numpydata = np.asarray(arr)
    im = Image.fromarray(numpydata, mode=mode)
    ts = type(size)
    if np.issubdtype(ts, np.signedinteger):
        percent = size / 100.0
        size = tuple((np.array(im.size) * percent).astype(int))
    elif np.issubdtype(type(size), np.floating):
        size = tuple((np.array(im.size) * size).astype(int))
    else:
        size = (size[1], size[0])
    func = {'nearest': 0, 'lanczos': 1, 'bilinear': 2, 'bicubic': 3, 'cubic': 3}
    imnew = im.resize(size, resample=func[interp])
    return np.array(imnew)


class SPE_MRI_dataset(Dataset):

    def __init__(self, split, dataset_root=None, length=0, keep_original_size=False):
        super(SPE_MRI_dataset, self).__init__()
        assert split in ['train', 'val', 'test'], 'split must be "train"|"val"|"test"'
        self.filepath_spe = []
        self.filenames_spe = []
        self.filepath_mri = []
        self.filenames_mri = []
        self.length = length
        self.split = split
        self.keep_original_size = keep_original_size
        
        if dataset_root is None:
            env_path = os.getenv('SPE_MRI_DATASET_ROOT', '')
            server_path = "/share/home/u24182/dataset/SPE_MRI"
            project_path = "/share/home/u24182/Hui_Su/FusionMamba-main/dataset/SPE_MRI"
            local_path = "/home/huisu/文档/FusionMamba-main/dataset/SPE_MRI"
            
            if env_path and os.path.exists(env_path):
                dataset_root = env_path
            elif os.path.exists(server_path):
                dataset_root = server_path
            elif os.path.exists(project_path):
                dataset_root = project_path
            elif os.path.exists(local_path):
                dataset_root = local_path
            else:
                dataset_root = env_path if env_path else server_path
        else:
            if not os.path.isabs(dataset_root):
                abs_path = os.path.abspath(dataset_root)
                if os.path.exists(abs_path):
                    dataset_root = abs_path
                else:
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    abs_path = os.path.join(script_dir, dataset_root)
                    if os.path.exists(abs_path):
                        dataset_root = abs_path
                    else:
                        dataset_root = os.path.abspath(dataset_root)
        
        if split == 'train':
            spe_dir = os.path.join(dataset_root, "crop_spe_128_20")
            mri_dir = os.path.join(dataset_root, "crop_mr1_128_20")
            
            if not os.path.exists(spe_dir):
                raise ValueError(f"训练集SPE文件夹不存在: {spe_dir}")
            if not os.path.exists(mri_dir):
                raise ValueError(f"训练集MRI文件夹不存在: {mri_dir}")
            
            spe_files = [f for f in os.listdir(spe_dir) 
                        if not f.startswith('.') 
                        and f.lower().endswith('.bmp')
                        and len(os.path.splitext(f)[0]) == 5]
            spe_files.sort()
            
            for spe_file in spe_files:
                spe_path = os.path.join(spe_dir, spe_file)
                mri_path = os.path.join(mri_dir, spe_file)
                
                if os.path.exists(mri_path):
                    self.filepath_spe.append(spe_path)
                    self.filepath_mri.append(mri_path)
                    self.filenames_spe.append(spe_file)
                    self.filenames_mri.append(spe_file)
            
            if self.length == 0:
                self.length = len(self.filepath_spe)
                
        elif split == 'val':
            # 验证集路径
            spe_dir = os.path.join(dataset_root, "ver_spe_renum")
            mri_dir = os.path.join(dataset_root, "ver_mri_renum")
            
            if not os.path.exists(spe_dir):
                raise ValueError(f"验证集SPE文件夹不存在: {spe_dir}")
            if not os.path.exists(mri_dir):
                raise ValueError(f"验证集MRI文件夹不存在: {mri_dir}")
            
            # 获取所有图像文件
            spe_files = [f for f in os.listdir(spe_dir) 
                        if not f.startswith('.') 
                        and f.lower().endswith(('.bmp', '.tif', '.jpg', '.png'))]
            spe_files.sort()
            
            for spe_file in spe_files:
                spe_path = os.path.join(spe_dir, spe_file)
                mri_path = os.path.join(mri_dir, spe_file)
                
                if os.path.exists(mri_path):
                    self.filepath_spe.append(spe_path)
                    self.filepath_mri.append(mri_path)
                    self.filenames_spe.append(spe_file)
                    self.filenames_mri.append(spe_file)
            
            self.length = len(self.filepath_spe)
            
        elif split == 'test':
            spe_dir = os.path.join(dataset_root, "test_spectY")
            mri_dir = os.path.join(dataset_root, "test_mr1")
            
            if not os.path.exists(spe_dir):
                raise ValueError(f"测试集SPE文件夹不存在: {spe_dir}")
            if not os.path.exists(mri_dir):
                raise ValueError(f"测试集MRI文件夹不存在: {mri_dir}")
            
            spe_files = [f for f in os.listdir(spe_dir) 
                        if not f.startswith('.') 
                        and f.lower().endswith('.bmp')
                        and len(os.path.splitext(f)[0]) == 3]
            spe_files.sort()
            
            for spe_file in spe_files:
                spe_path = os.path.join(spe_dir, spe_file)
                mri_path = os.path.join(mri_dir, spe_file)
                
                if os.path.exists(mri_path):
                    self.filepath_spe.append(spe_path)
                    self.filepath_mri.append(mri_path)
                    self.filenames_spe.append(spe_file)
                    self.filenames_mri.append(spe_file)

    def __getitem__(self, index):
        if self.split == 'train':
            actual_index = index % len(self.filepath_spe)
            
            spe_path = self.filepath_spe[actual_index]
            mri_path = self.filepath_mri[actual_index]

            image_spe = cv2.imread(spe_path, 0)
            if image_spe is None:
                raise ValueError(f"Failed to load image at {spe_path}")
            
            image_mri = cv2.imread(mri_path, 0)
            if image_mri is None:
                raise ValueError(f"Failed to load image at {mri_path}")

            target_size = int(os.getenv('IMG_SIZE', '128'))
            image_spe, image_mri = self.resize(image_spe, image_mri, 
                                              [target_size, target_size], 
                                              [target_size, target_size])

            if np.random.rand() > 0.5:
                image_spe = np.fliplr(image_spe)
                image_mri = np.fliplr(image_mri)
            
            if np.random.rand() > 0.5:
                image_spe = np.flipud(image_spe)
                image_mri = np.flipud(image_mri)
            
            k = np.random.randint(0, 4)
            if k > 0:
                image_spe = np.rot90(image_spe, k)
                image_mri = np.rot90(image_mri, k)
            
            brightness_factor = np.random.uniform(0.9, 1.1)
            image_spe = np.clip(image_spe * brightness_factor, 0, 255).astype(np.uint8)
            image_mri = np.clip(image_mri * brightness_factor, 0, 255).astype(np.uint8)
            
            contrast_factor = np.random.uniform(0.9, 1.1)
            mean_spe = image_spe.mean()
            image_spe = np.clip((image_spe.astype(np.float32) - mean_spe) * contrast_factor + mean_spe, 0, 255).astype(np.uint8)
            mean_mri = image_mri.mean()
            image_mri = np.clip((image_mri.astype(np.float32) - mean_mri) * contrast_factor + mean_mri, 0, 255).astype(np.uint8)

            image_spe = np.asarray(Image.fromarray(image_spe), dtype=np.float32) / 255.0
            image_spe = np.expand_dims(image_spe, axis=0)

            image_mri = np.asarray(Image.fromarray(image_mri), dtype=np.float32) / 255.0
            image_mri = np.expand_dims(image_mri, axis=0)

            return (
                torch.tensor(image_mri),
                torch.tensor(image_spe),
            )
            
        elif self.split == 'val':
            spe_path = self.filepath_spe[index]
            mri_path = self.filepath_mri[index]

            image_spe = cv2.imread(spe_path, 0)
            if image_spe is None:
                raise ValueError(f"Failed to load image at {spe_path}")

            image_mri = cv2.imread(mri_path, 0)
            if image_mri is None:
                raise ValueError(f"Failed to load image at {mri_path}")

            # keep_original_size: 保留原始图像尺寸
            if not self.keep_original_size:
                target_size = int(os.getenv('IMG_SIZE', '128'))
                image_spe, image_mri = self.resize(image_spe, image_mri,
                                                   [target_size, target_size],
                                                   [target_size, target_size])

            image_spe = np.asarray(Image.fromarray(image_spe), dtype=np.float32) / 255.0
            image_spe = np.expand_dims(image_spe, axis=0)

            image_mri = np.asarray(Image.fromarray(image_mri), dtype=np.float32) / 255.0
            image_mri = np.expand_dims(image_mri, axis=0)

            return (
                torch.tensor(image_mri),
                torch.tensor(image_spe),
            )
            
        elif self.split == 'test':
            spe_path = self.filepath_spe[index]
            mri_path = self.filepath_mri[index]
            
            image_spe = cv2.imread(spe_path, 0)
            if image_spe is None:
                raise ValueError(f"Failed to load image at {spe_path}")
            
            image_mri = cv2.imread(mri_path, 0)
            if image_mri is None:
                raise ValueError(f"Failed to load image at {mri_path}")

            # keep_original_size: 保留原始图像尺寸
            if not self.keep_original_size:
                target_size = int(os.getenv('IMG_SIZE', '128'))
                image_spe, image_mri = self.resize(image_spe, image_mri,
                                                   [target_size, target_size],
                                                   [target_size, target_size])

            image_spe = np.asarray(Image.fromarray(image_spe), dtype=np.float32) / 255.0
            image_spe = np.expand_dims(image_spe, axis=0)
            
            image_mri = np.asarray(Image.fromarray(image_mri), dtype=np.float32) / 255.0
            image_mri = np.expand_dims(image_mri, axis=0)

            return (
                torch.tensor(image_mri),
                torch.tensor(image_spe),
            )

    def __len__(self):
        return self.length if self.length > 0 else len(self.filepath_spe)

    def resize(self, data, data2, crop_size_img, crop_size_label):
        data = imresize(data, crop_size_img, interp='bicubic')
        data2 = imresize(data2, crop_size_label, interp='bicubic')
        return data, data2
