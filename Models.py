from torch import nn
from torchvision.models import densenet121, DenseNet121_Weights


class DenseNet121:
    def __init__(self, pretrained=True, dropout=0.2):
        self.pretrained = pretrained
        self.dropout = dropout

    def build_model(self):
        '''
        Build DenseNet-121 with one output for cardiomegaly
        Outputs: model --> gives one logit for each image (B, 1), apply sigmoid to get the probability
        '''
        weights = DenseNet121_Weights.IMAGENET1K_V1 if self.pretrained else None
        model = densenet121(weights=weights)

        # Replace the 1000 classes of ImageNet with one output
        n_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(n_features, 1)
        )

        return model
