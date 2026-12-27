import os
import torch
from torch.utils.data import Dataset, DataLoader
from Preprocessing import read_image, augment_image, normalize_image

# The index of each folder is its label
CLASSES = ["normal", "cardiomegaly"]


class DataGenerator2D(Dataset):
    """Generates data for PyTorch
    Reads the X-rays of one split (train, val or test) and prepares them for DenseNet-121.
    augment can be True, or a dictionary to change the strength, for example dict(max_angle=10, max_zoom=0.1)
    """

    def __init__(self, base_path, img_size=224, augment=False):

        self.base_path = base_path
        self.img_size = img_size
        self.augment = augment
        self.id = []
        self.labels = []

        for label, class_name in enumerate(CLASSES):
            for id_name in sorted(os.listdir(os.path.join(base_path, class_name))):
                if id_name.endswith('.png'):
                    self.id.append(id_name)
                    self.labels.append(label)

    def __len__(self):
        """Denotes the number of images in the split
        :return: number of images
        """
        return len(self.id)

    def __load__(self, id_name, label):
        image_path = os.path.join(self.base_path, CLASSES[label], id_name)
        image = read_image(image_path, self.img_size)

        # Augmentation is only for the training data
        if self.augment:
            options = self.augment if isinstance(self.augment, dict) else {}
            image = augment_image(image, **options)

        return normalize_image(image)

    def __getitem__(self, index):
        label = self.labels[index]
        image = self.__load__(self.id[index], label)

        return torch.from_numpy(image), torch.tensor([label], dtype=torch.float32)

    def get_loader(self, batch_size=32, shuffle=False, num_workers=0):
        """Groups the images into batches
        :return: DataLoader that gives images (B, 3, H, W) and labels (B, 1)
        """
        # persistent_workers keeps the workers alive between epochs, starting them is slow on Windows
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                          pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)

    def positive_weight(self):
        """Balances the two classes, to be used as pos_weight in BCEWithLogitsLoss
        :return: number of normal images / number of cardiomegaly images
        """
        positives = sum(self.labels)
        return torch.tensor([(len(self.labels) - positives) / positives], dtype=torch.float32)
