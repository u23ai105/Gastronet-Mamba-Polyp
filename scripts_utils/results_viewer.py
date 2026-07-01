import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img = mpimg.imread('eval.png')
plt.imshow(img)
plt.axis('off')  # hide axes
plt.show()
