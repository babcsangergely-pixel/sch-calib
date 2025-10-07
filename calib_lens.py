import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from scipy.signal import savgol_filter
import tifffile as tiff


# Read the TIFF image
img = tiff.imread('/home/babcsang/git_repositories/schlieren/sch-calib_1705-1706-1707-1708.tif')
# Convert image to a NumPy array
img_array = np.array(img)
img_array=img_array[:,:,0]
print(img_array.shape)  # Example: (height, width, channels)



plt.imshow(img_array, cmap='gray')  # 'gray' ensures it's shown correctly
plt.axis('off')  # Hide axes
plt.show()

# Let's say you want to cut a patch
cropped_array_lens = img_array[140:190, 90:200]  # [rows, cols]
col_dif=110

# Or: cut from center (example)
#center_h, center_w = img_array.shape[0] // 2, img_array.shape[1] // 2
#cropped_array = img_array[center_h-50:center_h+50, center_w-50:center_w+50]
cropped_array_background = img_array[:, 360:380]

#sum = np.sum(cropped_array_background)
background= np.mean(cropped_array_background) # sum/(100*130)

line_profile = np.mean(cropped_array_lens, axis = 0)
line_profile=line_profile/np.max(line_profile)*250


x = np.arange(0, col_dif)
x=x*(0.0508/5)/290 # A lencse hossza m-ben pixelekként, a fókusztávplság miatt az ötöde látszik a képen.
plt.plot(x, line_profile)

plt.ylabel("Fény intenzitás (I)")  # optional: add x-axis label
plt.xlabel("Távolság (m)")  # optional: add y-axis label
plt.show()

merged = np.concatenate((line_profile, x))
a=merged.reshape(2,col_dif)

# Now display the cropped version
plt.imshow(cropped_array_lens, cmap='gray')
plt.axis('off')
plt.show()

plt.imshow(cropped_array_background, cmap='gray')
plt.axis('off')
plt.show()

# közelítés a háttérhez
placebackground=col_dif
diff=abs(background-a[0][0])
for i in range (col_dif):
  if abs(background-a[0][i])<diff:
    placebackground=i
    diff=abs(background-a[0][i])
print(placebackground)
print(a[1][placebackground]) # a háttér intenzitása
print(a[0][placebackground])

# window_length must be odd and <= len(y)
# polyorder is the degree of the polynomial fit
ylp_smooth = savgol_filter(line_profile, window_length=11, polyorder=3)


plt.plot(x, ylp_smooth)
plt.ylabel("Fény intenzitás (I)")  # optional: add x-axis label
plt.xlabel("Távolság (m)")  # optional: add y-axis label
plt.show()

for i in range (col_dif):
  a[0][i]=ylp_smooth[i]

# ha van egy pixel aminek b az intenzitása akkor annak a helye az array-ben
ES=np.arange(0,251,1)
k=0.000223#m3/kg
ró=1.1843#kg/m3
L=0.5 #m
n=k*ró+1 # refractive index
cid=np.zeros(251)

Place=col_dif-1
for b in ES:
  diff=abs(b-a[0][0])
  for i in range (col_dif):
    if abs(b-a[0][i])<diff:
      Place=i
      diff=abs(b-a[0][i])
  eltérés=a[1][Place]-a[1][placebackground]
  eltérési_szög=eltérés/1 #m kis szögek esetén lehet közelíteni.
  cir=eltérési_szög*n/L #change in refractivee index
  cid[b]=cir/k


# a képlet használatával ki lehet számolni a sűrűséget.

ES=ES[20:240]
cid=cid[20:240]
cid_smooth = savgol_filter(cid, window_length=9, polyorder=3)
plt.plot(ES, cid_smooth)
plt.title("Sűrűség változás")  # <-- Title here
plt.ylabel("Sűrűség változás(kg/m4)")  # optional: add x-axis label
plt.xlabel("Fény intenzitás(I)")  # optional: add y-axis label
plt.grid()
plt.show()
#lens 50.8 mm	5 mm	4.9 mm	5187.2 mm	10000 mm
#Diameter	CT	ET	ROC	Focal length
#454 képkocka = 50.8mm
#1 képkocka = 0.11mm
pixel_length=50.8/290/1000
print(max(cid))
print(min(cid))

# Fit a line y = mx + b
mb, cov = np.polyfit(ES, cid_smooth, 1, cov=True)
m=mb[0]
b=mb[1]
dm=np.sqrt(cov[0,0])
db=np.sqrt(cov[1,1])


# Predicted y values
cid_smooth_fit = m * ES + b

# Plot
plt.scatter(ES, cid_smooth, label='Mérési eredmény')
plt.plot(ES, cid_smooth_fit, color='red', label=f'Illesztés: y = {m:.2f}x + {b:.2f}')
plt.legend()
plt.ylabel("Sűrűség változás(kg/m4)")  # optional: add x-axis label
plt.xlabel("Fény intenzitás(I)")
plt.grid()
plt.show()

print("m=",m,"+-",dm)
print("b=",b,"+-",db)
