import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from meshpose.utils.meshpose_inference import MeshPoseInference
from meshpose.utils import imread

CMAP = mcolors.LinearSegmentedColormap.from_list('RedGreen', ['red', 'green'])


def showverts(image, verts, size, color):
    # Front view uses the x coordinate (axis 0); side view uses the z/depth
    # coordinate (axis 2). Plot them on separate subplots so the two views are
    # distinguishable instead of being drawn on top of each other.
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    titles = ['Front view', 'Side view']
    for ax, axis, title in zip(axes, [0, 2], titles):
        ax.imshow(image)
        ax.scatter(verts[:, axis], verts[:, 1], s=size, color=color)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':

    image_path = 'assets/pexels-olly-3799115.jpg'
    bbox = [584, 32, 556, 704]  # COCO bbox definition (x,y,w,h)

    image = imread(image_path)

    meshpose = MeshPoseInference()
    outputs = meshpose(image, bbox)

    showverts(image, outputs['xyz_hp'], size=1, color=None)
    showverts(image, outputs['xyz_lp'], size=5, color=CMAP(outputs['vertex_vis_lp']))
