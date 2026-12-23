import numpy as np
from PIL import Image
from skimage.feature import hog

NAMES = ["black","grey","white","red","orange/brown","yellow","green","blue","purple","pink"]

def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)

def centre_hsv(im):
    w,h = im.size
    crop = im.crop((int(w*.2),int(h*.2),int(w*.8),int(h*.8))).resize((64,64))
    return np.asarray(crop.convert("HSV"), float).reshape(-1,3) / 255

def colour(im):
    hist,_ = np.histogramdd(centre_hsv(im), bins=(8,4,4), range=[(0,1)]*3)
    return unit(np.sqrt(hist.ravel()))

def shape(im):
    g = np.asarray(im.convert("L").resize((128,128)), float) / 255
    return unit(hog(g, orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2)))

def extract(im):
    c,s = colour(im), shape(im)
    return {"colour":c, "shape":s, "combined":np.r_[c,s] / np.sqrt(2)}

def dominant_colour(im):
    h,s,v = centre_hsv(im).T
    hue = np.select([h<.04, h<.11, h<.19, h<.45, h<.70, h<.83, h<.96], [3,4,5,6,7,8,9], 3)
    idx = np.where(v<.22, 0, np.where(s<.18, np.where(v>.7, 2, 1), hue))
    return NAMES[np.bincount(idx, minlength=10).argmax()]
