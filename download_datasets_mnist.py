from cProfile import label
import matplotlib.pyplot as plt

import deeplake
from matplotlib import image


ds = deeplake.load("hub://activeloop/mnist-train")
print(ds)


for i in range(5):  # أول 5 عينات
    img = ds.images[i].numpy().squeeze()
    lbl = ds.labels[i].numpy()
    plt.imshow(img, cmap="gray")
    plt.title(f"Label: {lbl}")
    plt.show()
