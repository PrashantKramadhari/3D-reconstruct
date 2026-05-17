import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


class STNKd(nn.Module):
    # T-Net a.k.a. Spatial Transformer Network
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.conv1 = nn.Sequential(nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64))
        self.conv2 = nn.Sequential(nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128))
        self.conv3 = nn.Sequential(nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024))

        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, k * k),
        )

    def forward(self, x):
        """
        Input: [B,k,N]
        Output: [B,k,k]
        """
        B = x.shape[0]
        device = x.device
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.max(x, 2)[0]

        x = self.fc(x)
        
        # Followed the original implementation to initialize a matrix as I.
        identity = (
            Variable(torch.eye(self.k, dtype=torch.float))
            .reshape(1, self.k * self.k)
            .expand(B, -1)
            .to(device)
        )
        x = x + identity
        x = x.reshape(-1, self.k, self.k)
        return x


class PointNetFeat(nn.Module):
    """
    Corresponds to the part that extracts max-pooled features.
    """
    def __init__(
        self,
        input_transform: bool = False,
        feature_transform: bool = False,
    ):
        super().__init__()
        self.input_transform = input_transform
        self.feature_transform = feature_transform

        if self.input_transform:
            self.stn3 = STNKd(k=3)
        if self.feature_transform:
            self.stn64 = STNKd(k=64)

        # point-wise mlp
        self.conv1 = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64))
        self.conv2 = nn.Sequential(nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128))
        self.conv3 = nn.Sequential(nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024))

    def forward(self, pointcloud):
        """
        Input:
            - pointcloud: [B,N,3]
        Output:
            - Global feature: [B,1024]
            - ...
        """
        B, N, _ = pointcloud.shape
        
        # transpose to [B,3,N] for conv1d
        x = pointcloud.transpose(2, 1)
        
        # input transformation
        if self.input_transform:
            trans = self.stn3(x)
            x = torch.bmm(trans, x)
            
        # first point-wise convolution
        x = F.relu(self.conv1(x))
        
        # feature transformation
        if self.feature_transform:
            trans_feat = self.stn64(x)
            x = torch.bmm(trans_feat, x)
        else:
            trans_feat = None
            
        # remaining point-wise convolutions
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # max pooling to get global feature
        global_feat = torch.max(x, 2)[0]  # [B, 1024]
        
        return global_feat, trans_feat


class PointNetCls(nn.Module):
    def __init__(self, num_classes, input_transform, feature_transform):
        super().__init__()
        self.num_classes = num_classes
        
        # extracts max-pooled features
        self.pointnet_feat = PointNetFeat(input_transform, feature_transform)
        
        # returns the final logits from the max-pooled features.
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, pointcloud):
        """
        Input:
            - pointcloud [B,N,3]
        Output:
            - logits [B,num_classes]
            - ...
        """
        # Extract global features using PointNetFeat
        global_feat, trans_feat = self.pointnet_feat(pointcloud)
        
        # Pass through classifier MLP to get logits
        logits = self.classifier(global_feat)
        
        return logits, trans_feat


class PointNetPartSeg(nn.Module):
    def __init__(self, m=50, num_classes=16):
        super().__init__()
        self.m = m  # number of part categories
        self.num_classes = num_classes  # number of object classes
        
        # Feature extraction backbone (similar to PointNetFeat but we need local features too)
        self.input_transform = True
        self.feature_transform = True
        
        if self.input_transform:
            self.stn3 = STNKd(k=3)
        if self.feature_transform:
            self.stn64 = STNKd(k=64)
            
        # Point-wise MLPs for feature extraction
        self.conv1 = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64))
        self.conv2 = nn.Sequential(nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128))
        self.conv3 = nn.Sequential(nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024))
        
        # Segmentation head - combines local, global features, and class information
        # 1024 (global) + 64 (local) + num_classes (class one-hot) = 1088 + num_classes
        self.seg_conv1 = nn.Sequential(nn.Conv1d(1024 + 64 + num_classes, 512, 1), nn.BatchNorm1d(512))
        self.seg_conv2 = nn.Sequential(nn.Conv1d(512, 256, 1), nn.BatchNorm1d(256))
        self.seg_conv3 = nn.Sequential(nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128))
        self.seg_conv4 = nn.Conv1d(128, m, 1)  # Final output layer

    def forward(self, pointcloud, class_labels=None):
        """
        Input:
            - pointcloud: [B,N,3]
            - class_labels: [B] (optional, object class labels)
        Output:
            - logits: [B,50,N] | 50: # of point labels
            - ...
        """
        B, N, _ = pointcloud.shape
        
        # Transpose to [B,3,N] for conv1d
        x = pointcloud.transpose(2, 1)
        
        # Input transformation
        if self.input_transform:
            trans = self.stn3(x)
            x = torch.bmm(trans, x)
        else:
            trans = None
            
        # First convolution (save local features)
        x = F.relu(self.conv1(x))
        local_feat = x  # [B, 64, N] - save for later concatenation
        
        # Feature transformation
        if self.feature_transform:
            trans_feat = self.stn64(x)
            x = torch.bmm(trans_feat, x)
        else:
            trans_feat = None
            
        # Continue with point-wise convolutions
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Global max pooling
        global_feat = torch.max(x, 2)[0]  # [B, 1024]
        
        # Expand global features to match point dimension
        global_feat_expanded = global_feat.unsqueeze(2).expand(-1, -1, N)  # [B, 1024, N]
        
        # Create class one-hot encoding and expand to match point dimension
        if class_labels is not None:
            class_one_hot = F.one_hot(class_labels, num_classes=self.num_classes).float()  # [B, num_classes]
            class_one_hot_expanded = class_one_hot.unsqueeze(2).expand(-1, -1, N)  # [B, num_classes, N]
            # Concatenate global, local, and class features
            combined_feat = torch.cat([global_feat_expanded, local_feat, class_one_hot_expanded], dim=1)
        else:
            # If no class labels provided, use zeros
            class_zeros = torch.zeros(B, self.num_classes, N, device=pointcloud.device)
            combined_feat = torch.cat([global_feat_expanded, local_feat, class_zeros], dim=1)
        
        # Segmentation head
        x = F.relu(self.seg_conv1(combined_feat))
        x = F.relu(self.seg_conv2(x))
        x = F.relu(self.seg_conv3(x))
        logits = self.seg_conv4(x)  # [B, m, N]
        
        return logits, trans_feat


class PointNetAutoEncoder(nn.Module):
    def __init__(self, num_points):
        super().__init__()
        self.num_points = num_points
        self.pointnet_feat = PointNetFeat()

        # Decoder is just a simple MLP that outputs N x 3 (x,y,z) coordinates.
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, num_points * 3)  # Output N*3 coordinates
        )

    def forward(self, pointcloud):
        """
        Input:
            - pointcloud [B,N,3]
        Output:
            - pointcloud [B,N,3]
            - ...
        """
        B, N, _ = pointcloud.shape
        
        # Encode: Extract global features using PointNetFeat
        global_feat, trans_feat = self.pointnet_feat(pointcloud)
        
        # Decode: Generate point cloud from global features
        reconstructed_flat = self.decoder(global_feat)  # [B, num_points*3]
        
        # Reshape to point cloud format
        reconstructed = reconstructed_flat.view(B, self.num_points, 3)  # [B, num_points, 3]
        
        return reconstructed, trans_feat


def get_orthogonal_loss(feat_trans, reg_weight=1e-3):
    """
    a regularization loss that enforces a transformation matrix to be a rotation matrix.
    Property of rotation matrix A: A*A^T = I
    """
    if feat_trans is None:
        return 0

    B, K = feat_trans.shape[:2]
    device = feat_trans.device

    identity = torch.eye(K).to(device)[None].expand(B, -1, -1)
    mat_square = torch.bmm(feat_trans, feat_trans.transpose(1, 2))

    mat_diff = (identity - mat_square).reshape(B, -1)

    return reg_weight * mat_diff.norm(dim=1).mean()
