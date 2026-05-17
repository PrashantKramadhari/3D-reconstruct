from pathlib import Path
from typing import Optional, Callable, Tuple
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import gdown
import zipfile
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torch.utils.data import DataLoader

##########################################
# Constants and utilities for Part 1
##########################################
BASE_DATA_PATH = Path(".") / "data"
ZIP_PATH = BASE_DATA_PATH / "part1.zip"
DATA_PATH = BASE_DATA_PATH / "part1"
FRUIT_CLASS_NAMES = [
    "granny_smith", "strawberry", "orange", "lemon", "fig",
    "pineapple", "banana", "jackfruit", "custard_apple", "pomegranate",
]

def create_feature_extractor(model_name: str, pretrained_cfg: str, device: str = "cuda:0"):
    model = timm.create_model(model_name, pretrained=True, pretrained_cfg=pretrained_cfg)
    # Attach the pretrained transform pipeline to the model for easy access
    model.transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    model.head = torch.nn.Identity()
    return model.eval().to(device)

datas = {}

def download_data():
    BASE_DATA_PATH.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        file_id = "1qNFjQIBck90I41aiJMpZR70NZRHQtEqE"
        gdown.download(f"https://drive.google.com/uc?id={file_id}", output=str(ZIP_PATH), quiet=True)

    if not DATA_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(str(BASE_DATA_PATH))

def load_data(split_name: str):
    download_data()
    images = np.load(DATA_PATH / f"{split_name}_images.npy")
    labels = np.load(DATA_PATH / f"{split_name}_labels.npy")
    return images, labels

def get_data(split_name: str):
    if split_name not in datas:
        datas[split_name] = load_data(split_name)
    return datas[split_name]

class FruitDataset(torch.utils.data.Dataset):
    def __init__(self, split_name: str, transform: Optional[Callable] = None):
        self.images, self.labels = get_data(split_name)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image = Image.fromarray(image)
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    @property
    def num_classes(self):
        return int(np.max(self.labels) + 1)

def visualize_samples(split_name: str, num_rows: int = 2, figsize: tuple[int, int] = (10, 5), seed: int = 0):
    dataset = FruitDataset(split_name)
    random = np.random.RandomState(seed)
    _, axes = plt.subplots(num_rows, dataset.num_classes // num_rows, figsize=figsize)
    for class_idx in range(dataset.num_classes):
        row = class_idx // (dataset.num_classes // num_rows)
        col = class_idx % (dataset.num_classes // num_rows)
        class_indices = np.where(dataset.labels == class_idx)[0]
        random_idx = random.choice(class_indices)
        img, _ = dataset[random_idx]
        axes[row, col].imshow(img)
        axes[row, col].set_title(f"{FRUIT_CLASS_NAMES[class_idx]}")
        axes[row, col].axis('off')
    plt.tight_layout()
    plt.show()

#########################################
# Part 1.1: Training a linear probe
#########################################
def get_features(
    split_name: str,
    feature_extractor: torch.nn.Module,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = "cuda:0",
):
    """Get the features for the given split. Hint: use torch.no_grad() to disable gradient computation."""
    
    # FIX 1: Pass the model's transform to ensure images are preprocessed correctly
    dataset = FruitDataset(split_name, transform=feature_extractor.transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    feature_list = []
    label_list = []
    
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            features = feature_extractor(images)
            feature_list.append(features.cpu().numpy())
            label_list.append(labels.numpy())
            
    features = np.concatenate(feature_list, axis=0)
    labels = np.concatenate(label_list, axis=0)
    num_classes = int(len(np.unique(labels)))
    
    return features, labels, num_classes

class FeaturesDataset(torch.utils.data.Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, num_classes: int):
        self.features = features
        self.labels = labels
        self.num_classes = num_classes
        
    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]

    def __len__(self):
        return len(self.labels)

    @classmethod
    def create(cls, split_name: str, feature_extractor: torch.nn.Module, **kwargs):
        features, labels, num_classes = get_features(split_name, feature_extractor, **kwargs)
        return cls(features, labels, num_classes)

def train_linear_probe(
    features_dataset: FeaturesDataset,
    num_epochs: int = 32,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-2,
    num_workers: int = 4,
    device: str = "cuda:0",
):
    """Train a linear probe on the training split of the fruit dataset."""
    
    dataloader = DataLoader(
        features_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    sample_feature, _ = features_dataset[0]
    input_dim = sample_feature.shape[0]
    num_classes = getattr(features_dataset, 'num_classes', int(np.max(features_dataset.labels) + 1))
    
    linear_probe = nn.Linear(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(linear_probe.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    epoch_losses = []
    
    for epoch in range(num_epochs):
        linear_probe.train()
        running_loss = 0.0
        num_batches = 0
        
        for features, labels in dataloader:
            # Robustly handle numpy -> tensor conversion
            if isinstance(features, np.ndarray):
                features = torch.as_tensor(features, dtype=torch.float32)
            if isinstance(labels, np.ndarray):
                labels = torch.as_tensor(labels, dtype=torch.long)
                
            features, labels = features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            logits = linear_probe(features)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            num_batches += 1
            
        avg_loss = running_loss / num_batches
        epoch_losses.append(avg_loss)
        
    return linear_probe, epoch_losses

def evaluate_linear_probe(
    features_dataset: FeaturesDataset,
    linear_probe: torch.nn.Module,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = "cuda:0",
):
    linear_probe.eval()
    loader = torch.utils.data.DataLoader(
        features_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    correct = 0
    total = 0
    
    for x, y in loader:
        # FIX 2: Ensure inputs are tensors and on device
        if isinstance(x, np.ndarray):
            x = torch.as_tensor(x, dtype=torch.float32)
        if isinstance(y, np.ndarray):
            y = torch.as_tensor(y, dtype=torch.long)
            
        x, y = x.to(device), y.to(device)
        
        with torch.no_grad():
            outputs = linear_probe(x)
            
        preds = outputs.argmax(dim=1)
        total += y.size(0)
        correct += (preds == y).sum().item()
        
    accuracy = correct / total
    return accuracy

###############################################################
# Part 1.2: Analyzing representations out-of-distribution
###############################################################
def find_nearest_neighbors(
    query_features: np.ndarray, features: np.ndarray, k: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """Find the k nearest neighbors of the given query features according to cosine similarity."""
    
    dot_products = features @ query_features
    query_norm = np.linalg.norm(query_features)
    feature_norms = np.linalg.norm(features, axis=1)
    
    # Add epsilon to prevent division by zero
    similarities = dot_products / (query_norm * feature_norms + 1e-8)
    
    # argsort returns ascending indices, reverse to get largest first
    indices = np.argsort(similarities)[::-1][:k]
    top_similarities = similarities[indices]
    
    return indices, top_similarities

def visualize_nearest_neighbors(photo_features, sketch_features, method_name, query_index, k=5):
    _, axes = plt.subplots(1, k + 1, figsize=(3 * (k + 1), 3))
    photo_dataset = FruitDataset("photo_val")
    query_image, query_label = photo_dataset[query_index]
    axes[0].imshow(query_image)
    axes[0].set_title(f"Query: {FRUIT_CLASS_NAMES[query_label]}")
    axes[0].axis('off')

    sketch_dataset = FruitDataset("sketch_val")
    nearest_indices, similarities = find_nearest_neighbors(
        photo_features[method_name][query_index], sketch_features[method_name], k=k
    )

    for i, (index, similarity) in enumerate(zip(nearest_indices, similarities)):
        sketch_image, sketch_label = sketch_dataset[index]
        axes[i+1].imshow(sketch_image)
        axes[i+1].set_title(f"{FRUIT_CLASS_NAMES[sketch_label]}\nSimilarity: {similarity:.3f}")
        axes[i+1].axis('off')

    plt.tight_layout()
    plt.show()
