"""Validate model shapes for supported grayscale and RGB datasets."""
import pytest
import torch

from model import model_init


@pytest.mark.parametrize("dataset, channels, classes", [
    ("mnist", 1, 10),
    ("fashion_mnist", 1, 10),
    ("emnist_balanced", 1, 47),
    ("emnist_byclass", 1, 62),
    ("svhn", 3, 10),
    ("cifar10", 3, 10),
    ("cifar100", 3, 100),
])
def test_model_shapes(dataset, channels, classes):
    size = 28 if channels == 1 else 32
    # Meta tensors check the entire forward pass without allocating ResNet weights.
    with torch.device("meta"), torch.no_grad():
        image = torch.zeros(2, channels, size, size)
        resnet = model_init({"dataset": dataset, "model_name": "resnet18"}).eval()
        assert resnet.conv1.in_channels == channels
        assert resnet(image).shape == (2, classes)
        if channels == 1:
            small = model_init({"dataset": dataset, "model_name": "net_mnist"}).eval()
            assert small(image).shape == (2, classes)


@pytest.mark.parametrize("dataset", ["mnist", "cifar10"])
def test_vgg18_is_explicitly_unsupported(dataset):
    with pytest.raises(ValueError, match="Unsupported model 'vgg18'"):
        model_init({"dataset": dataset, "model_name": "vgg18"})


def test_net_mnist_rejects_rgb():
    with pytest.raises(ValueError, match="net_mnist"):
        model_init({"dataset": "svhn", "model_name": "net_mnist"})
