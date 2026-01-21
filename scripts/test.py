import torch, gsplat
import nvdiffrast.torch as dr
print(dr.__version__)
print(torch.cuda.get_device_name())
print(torch.__version__)
print(gsplat.__version__)
