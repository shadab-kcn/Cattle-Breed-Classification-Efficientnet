import torch
import torch.nn.functional as F
import numpy as np


class GradCAM2D:
    """Grad-CAM for 2D image CNNs (breed classifier, facial identification
    backbone). Same hook-based mechanics as GradCAM1D, generalized in two
    ways needed by the other modules:

    1. `score_fn`: by default the score backpropagated is the predicted
       class's logit (standard Grad-CAM for a softmax classifier, exactly
       what Breed_Classification_Explainability.ipynb's compute_grad_cam()
       does). But the facial identification backbone has had its
       classification head stripped (see facial_recognition/model.py) and
       outputs an embedding, not logits -- there is no "predicted class"
       to backprop. Passing a custom `score_fn(model_output) -> scalar
       tensor` lets the caller backprop something else instead, e.g. the
       cosine similarity between the query embedding and a target gallery
       embedding, which is what actually drives an identify decision.
    2. `target_class`: optional explicit class index instead of argmax,
       useful for asking "why didn't the model predict class X" as well
       as "why did it predict what it did".

    Register once per model + target layer (the hooks stay attached), then
    call generate() per image.
    """

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, x, target_class=None, score_fn=None):
        """
        x: (1, C, H, W) tensor, already on the model's device.
        score_fn: optional callable(model_output) -> scalar tensor to
            backprop instead of a classifier logit (see class docstring).
            When provided, `target_class` is ignored and the returned
            pred_class is None.
        Returns (cam: np.ndarray of shape (H, W) in [0, 1], pred_class: int | None).
        """

        self.model.zero_grad()

        output = self.model(x)

        if score_fn is not None:
            score = score_fn(output)
            pred_class = None
        else:
            pred_class = target_class if target_class is not None else output.argmax(dim=1).item()
            score = output[0, pred_class]

        score.backward()

        # activations/gradients: (1, C, h, w)
        acts = self.activations[0].detach().cpu().numpy()
        grads = self.gradients[0].detach().cpu().numpy()

        weights = grads.mean(axis=(1, 2))  # (C,)
        cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
        cam = cam / (cam.max() + 1e-8)

        cam_img = torch.nn.functional.interpolate(
            torch.tensor(cam)[None, None, ...],
            size=(x.shape[-2], x.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )

        return cam_img.squeeze().numpy(), pred_class


def unnormalize_image(img_tensor, mean, std):
    """Undo torchvision's Normalize() for display -- returns an (H, W, C)
    array in [0, 1]. img_tensor: (C, H, W), already off the batch dim."""
    img = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    return np.clip(img, 0, 1)


class GradCAM1D:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, x):

        self.model.zero_grad()

        logits = self.model(x)

        pred = logits.argmax(dim=1)

        score = logits[:, pred]

        score.backward()

        weights = self.gradients.mean(dim=2, keepdim=True)

        cam = (weights * self.activations).sum(dim=1)

        cam = torch.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=x.shape[1],
            mode="linear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam