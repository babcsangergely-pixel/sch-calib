#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 27 12:13:17 2023

@author: vavrik
"""

from defines import schl_data
from defines import lang, ds_shots, dw_shots, all_shots, new_shots, length_pixel
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time
import scipy.interpolate
from matplotlib.colors import LogNorm
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
import matplotlib.image
import pickle
import h5py
import glob
import os, sys
import cv2



#HDF5 load
def load_hdf5(shot, diag="", cam=""):
    path = "/data/SPI/Data/"
    search = path+"*{:05d}*/*".format(shot)+diag+"*.h5"
    print(search)
    try:
        filename = glob.glob(search)[0]
    except:
        raise Exception("File not found for shot "+str(shot))
    print(filename)
    
    f = h5py.File(filename, 'r')
    #print(f["Settings/Record rate(fps)"][0])
    dataset = f["ROIP/ROIP1/ROIP1Data"]
    #print(type(dataset)==h5py._hl.dataset.Dataset)
    #data = dataset[:,:,2:130]
    #f.close()
    return dataset, f["Settings"]


## outdata write and load
def loadfile(filename):
    with open(filename,'rb') as f:  
        return pickle.load(f)    

def savefile(filename,variables):
    with open(filename, 'wb') as f:  
        pickle.dump(variables, f)

class outdata:
    def __init__(self, pano, framerate, shot, diag, fri, frames, dxi, csi, fullcs,
                 frame_start, vid_start,vid_end, pellet_speed, pellet_speed_std, dimming):
        self.shot=shot  #Shotnumber
        self.framerate=framerate
        self.diag=diag  #Short diagnostic data, eg. "gap1_ver"
        self.fri=np.array(fri) 
        self.frames=np.array(frames) #Frame array of valid frames
        self.dxi=np.array(dxi) #moving of stuff in frame
        self.px_per_ms = dxi*framerate/1000
        self.csi=np.array(csi) #max of cross correlation per frame
        self.fullcs=fullcs #unfiltered cs
        self.timeax=(self.frames+frame_start)/framerate*1000
        self.vid_start,self.vid_end = vid_start,vid_end
        self.pano=pano #the panorama image itself
        self.pellet_speed, self.pellet_speed_std =  pellet_speed, pellet_speed_std
        self.dimming = dimming




def get_trigger(vid,thresh=0.6, preset="gap1_hor",plot=True):
    sumf=[]
    for frame in vid:
        sumf.append(np.sum(frame))
    sumf=sumf/np.max(sumf[:130])
    if preset[:4] == "gap1":
        sumf= savgol_filter(sumf, 30, 3)
    sumf=(sumf-0.4*np.min(sumf))/(1-0.4*np.min(sumf))
    
    sign = sumf<=thresh
    print("intensity min at:", np.argmin(sumf))
        
    if plot:
        plt.figure()
        plt.plot(np.arange(len(sumf)),sumf,"green")
        plt.show()
    try:
        
        pos1=max(min(min(np.where(np.convolve(sign, [1, -1]) == 1))),0)
        #-pos1
    except Exception:
        if plot:
            plt.figure()
            plt.plot(np.arange(len(sumf)),sumf,"green")
            plt.show()
        #print("triggers cannot be found")
        raise Exception("triggers cannot be found")
        
   
    
    if min(sumf)>thresh:
        raise Exception("Intensity does not cross treshold")
        
        
    if preset in ["gap3_hor","gap3_ver"]:
        trigs2=np.where(np.convolve(sign[pos1:pos1+100], [1, -1]) == -1)[0]
        #print("aaa", trigs2[0]+pos1)
        if plot:
            plt.plot(np.arange(len(sumf)),sumf,"green")
            plt.plot(np.convolve(sign, [1, -1])/2+thresh)
            plt.plot([pos1-40,pos1+trigs2[0]+10],[1,1],"o")
            plt.xlim(pos1-200,pos1+200)
            plt.show()
        t1 = max(0, pos1-15*trigs2[0]-90)
        t2 = min(pos1+trigs2[0]+20, len(sumf)-2)
        return [t1,t2]#pos1-3*trigs2[0]-35
    
    trigs2=min(np.where(np.convolve(sign[:pos1+350], [1, -1]) == -1))
    #print("end triggers: ",trigs2)
    if len(trigs2)>2:
        #if preset == "gap1g": pos2=trigs2[-1]
        #else:
        pos2=trigs2[1]
        if trigs2[1]-pos1 < 80:# and trigs2[2]<len(sumf):# 
            pos2=trigs2[2]
        print("more than 2 triggers",trigs2, pos2)
    else:
        pos2=max(trigs2)
      
    if np.argmin(sumf[:pos1+350]) > pos2:
        pos2=np.argmin(sumf[:pos1+350])
    if max(sumf)>1.5 and preset[:4]=="gap1": #if it was dark in the beginning
        posb=min(min(np.where(np.convolve(sumf>1.3, [1, -1]) == 1)))
        if posb<pos2: pos2=posb
    
    pos1 = pos1-5; pos2=pos2+int((pos2-pos1)/5)+5
    if pos2-pos1<40: pos1 = pos1-12; pos2=pos2+10
    if pos2-pos1<20: 
        a = (pos1+pos2)/2
        d = pos2-pos1
        pos1=int(a-2*d-2); pos2=int(a+2*d+2)
    if pos1<0: pos1=0
    if pos2>len(sumf): pos2=len(sumf)
    #print("pos12: ",pos1, pos2)
     
    if plot:
        plt.plot(np.arange(len(sumf)),sumf,"green")
        plt.plot(np.convolve(sign, [1, -1])/2+thresh)
        #plt.xlim((pos1-10,min(pos1+pos2+20,len(sumf))))
        plt.plot([pos1,pos2],[sumf[pos1],sumf[pos2]],"o")
        #plt.ylim((0,1.2))
        plt.show()
    return [pos1,pos2]


def load_vid(shot, preset="gap1_ver", camera="", plot = False, d_trigger=[0,0]):
    vid_start,vid_end=0,1400
    if preset=="gap3_hor": vid_start,vid_end=0,1800
    if preset=="gap3_ver": 
        if shot > 1281: vid_start,vid_end=200,2000
        elif shot < 900: vid_start,vid_end=200,1000
        else: vid_start,vid_end=0,450
    
    if preset=="gap1_ver"  : trigger_thresh=0.83
    elif preset=="gap1_hor": trigger_thresh=0.91
    elif preset=="gap3_hor": 
        if shot<500 or shot>1010: trigger_thresh=0.96
        else: trigger_thresh=0.6
    elif preset=="gap3_ver": 
        if shot > 1281: trigger_thresh=0.94
        else: trigger_thresh=0.87
    elif preset=="gap1g": trigger_thresh=0.95
    else: trigger_thresh=0.85
    
    try: 
        dataset,settings=load_hdf5(shot, preset)
        print("Loaded data shape: ",dataset.shape)
        data = np.moveaxis(
            dataset[int(dataset.shape[0]*0.3):int(dataset.shape[0]*0.7),
                    int(dataset.shape[1]*0.3):int(dataset.shape[1]*0.7),
                    vid_start:vid_end], 2,0)#
        
        #data = np.moveaxis(dataset[:,:,vid_start:vid_end], 2,0)
        framerate = settings["Record rate(fps)"][0]
        vid_startframe = max(0,settings["Start frame"][0]+vid_start)
        
        vid_start1,vid_end1=get_trigger(data,thresh=trigger_thresh,
                                        plot=plot,preset=preset)#*speedup
        vid_end = vid_end1 + vid_start + d_trigger[1]
        vid_start = vid_start1 + vid_start + d_trigger[0]
        print("vid start, end, len: ", vid_start, vid_end, vid_end1-vid_start1)
        vid=np.moveaxis(dataset[:,:,vid_start:vid_end], 2,0)
    except Exception as error: 
        print("error", error, ": shot ",shot, preset) 
        print("loading tiff for", shot)
        if camera=="":
            if preset=="gap1_ver" and shot > 362 and shot < 808: camera='phot9'
            elif preset=="gap1_hor": camera='phot8'
            elif preset=="gap3_hor": camera='phot5'
            elif preset=="gap3_ver": camera='phot4'
            else: print("No camera index known")
        shad=schl_data(shot,camera=camera)
        data = shad.data[:vid_end]
        framerate = shad.framerate
        vid_startframe = shad.startframe
        if data.shape[0] > 150:
            vid_start1,vid_end1=get_trigger(data,thresh=trigger_thresh,plot=plot)
        else:
            vid_start1 = 0
            vid_end1 = data.shape[0]-1
        vid_end = vid_end1 + vid_start + d_trigger[1]
        vid_start = vid_start1 + vid_start + d_trigger[0]
        print("vid start, end, len: ", vid_start, vid_end, vid_end1-vid_start1)
        vid=data[vid_start1:vid_end1]
            
    #if (data.any() > 0) == False:
    #    raise Exception("Data array has no positive elements")
    
    
    if preset in ["gap3_hor","gap3_ver","gap1h"]:
        vid = np.flip(vid,axis=2)
    if preset == "gap1i" and shot > 1480 and shot < 1520:
        vid = np.flip(vid,axis=2)
    if preset == "gap1i" and shot > 1570 and shot < 1590:
        vid = np.flip(vid,axis=2)
    vid=vid-np.min(vid)
    vid_startframe = vid_startframe  + vid_start1
    
    return vid, framerate, vid_startframe
    
def reshuffle_900_gap3(shot=903):
    if shot == 903: ipellet = 499;
    elif shot == 904: ipellet = 760;
    else: return
    diag = "gap3_ver"
    
    clen=60
    
    dataset,settings=load_hdf5(shot, diag)
    print("Loaded data shape: ",dataset.shape)
    pic0=np.array(dataset[:,:,ipellet-clen:ipellet+2*clen+1])
    
    #data = np.moveaxis(dataset[:,:,vid_start:vid_end], 2,0)
    framerate = settings["Record rate(fps)"][0]*4/3
    vid_startframe = (settings["Start frame"][0]+ipellet-clen)*4/3
    print(framerate, vid_startframe)
    
    # matplotlib.image.imsave("/home/vavrik/git_repositories/Schlieren/out/snap_"+
    #                   str(shot)+"_"+diag+".png", pic,cmap="gray")
    
    
    pic2=np.zeros((384,512,4*clen))
    for i in range(clen):
        pic2[   :192,:,i*4+0] = pic0[   :192,:,i*3+0]
        pic2[192:   ,:,i*4+0] = pic0[320:   ,:,i*3+0]
        
        pic2[:      ,:,i*4+1] = pic0[ 64:448,:,i*3+1]
        
        pic2[   :128,:,i*4+2] = pic0[128:256,:,i*3+2]
        pic2[256:   ,:,i*4+2] = pic0[256:384,:,i*3+2]
        pic2[128:192,:,i*4+2] = pic0[   :64 ,:,i*3+1]
        pic2[192:256,:,i*4+2] = pic0[448:   ,:,i*3+1]
        
        pic2[ 64:192,:,i*4+3] = pic0[   :128,:,i*3+2]
        pic2[192:320,:,i*4+3] = pic0[384:   ,:,i*3+2]
        pic2[   :64 ,:,i*4+3] = pic0[192:256,:,i*3+3]
        pic2[320:   ,:,i*4+3] = pic0[256:320,:,i*3+3]
    
    for i in range(clen):
        plt.imshow(pic2[:,:,4*i],cmap="gray")
        plt.axis('off')
        plt.show()
        
    outdict = {
        "data": pic2,
        "Record rate(fps)" : framerate,
        "Start frame" : int(vid_startframe+0.35)
        }
    print(outdict)
    savefile("/data/SPI/Processed_data/movies/reshuffled_"+str(shot)+"_gap3_ver.pickle",outdict)
    return outdict
    

def animate_pellet(shot, preset="gap1_ver", camera="", forma = ".gif", d_trigger=[0,0]):
    vid, framerate, startframe = load_vid(shot, preset, camera,d_trigger=d_trigger)
    vid_len=vid.shape[0]
    fig, ax = plt.subplots()
    # if preset=="gap3_hor":
    #     vid = np.flip(vid,axis=2)
    # if preset=="gap3_ver":
    #     vid = np.flip(vid,axis=2)
    vmax=np.max(vid)
    vmin=np.min(vid)*1.2
    if shot < 1200:
        vid = vid[:,:,90:]
    im=ax.imshow(vid[vid_len-19],cmap="gray",vmin=vmin, vmax=vmax)
    ax.axis('off')
    plt.title("Shot #"+str(shot)+ " {:3.2f} ms".format((startframe)/framerate*1000))
    
    def update(frame):
        im.set_data(vid[frame])
        plt.title("Shot #"+str(shot)+ " {:3.2f} ms".format((frame+startframe)/framerate*1000))
        print(frame)
        return im
    
    ani = animation.FuncAnimation(fig=fig, func=update, frames=vid_len, interval=30)
    fps = max(5,int(vid_len**0.9/10))
    if d_trigger==[0,0]:
        ani.save("/home/vavrik/git_repositories/Schlieren/out/vid_"+str(shot)+"_"+preset+forma, fps=fps)
    else:
        ani.save("/home/vavrik/git_repositories/Schlieren/out/vid_"+str(shot)+"_"+preset+str(d_trigger[0])+"-"+str(d_trigger[1])+forma, fps=fps)
    return ani
    
def save_snap(shot, frame, preset="gap1_ver", camera="", do_trigger=True,
              enhance = 0):
    if do_trigger:
        vid = load_vid(shot, preset, camera)[0]
        pic = vid[frame]
        bg = vid[0]
    else:
        try: 
            dataset,settings=load_hdf5(shot, preset)
            print("Loaded data shape: ",dataset.shape)
            pic = dataset[:,:,frame]
            bg = dataset[:,:,0]
        except:
            print("loading tiff for", shot)
            if camera=="":
                if preset=="gap1_ver" and shot > 362 and shot < 808: camera='phot9'
                elif preset=="gap1_hor": camera='phot8'
                elif preset=="gap3_hor": camera='phot5'
                elif preset=="gap3_ver": camera='phot4'
                else: print("No camera index known")
            shad=schl_data(shot,camera=camera)
            pic = shad.data[frame]
            bg = shad.data[0]
    
    if enhance>0:
        pic_o=pic*1.0
        pic=pic-1.0*bg+80
        
        pic[pic<0]=0
        # 
        gra = np.gradient(pic_o, axis=1)
        gra[pic_o>1499] = 0
        gra[pic_o<150] = 0
        #gra[pic<60] = 0
        # gra[gra>200] = 0
        # gra[gra<-100] = 0
        # pic=pic/np.max(pic)
        # gra=gra/np.max(gra)
        # pic_o[pic_o>1500]=1500
        bg2=bg-1400
        bg2[bg<1500] = 0
        
        pic_o=pic_o-bg2
        pic = pic_o+2*pic
        
        gra = np.gradient(pic, axis=1)
        pic=pic+gra-250
        pic[pic<0]=0
        pic[pic>1500] = 1500
        
        #pic = pic_o**0.5+5*pic#**2*gra
    
    
    matplotlib.image.imsave("/home/vavrik/git_repositories/Schlieren/out/snap_"+
                      str(shot)+"_"+preset+".png", pic,cmap="gray")
    plt.imshow(pic,cmap="gray")#,vmax=vmax
    plt.axis('off')
    #plt.colorbar()
    plt.title("Shot #"+str(shot)+ " "+ preset)
    # plt.savefig("/home/vavrik/git_repositories/Schlieren/out/snap_"+str(shot)+"_"+preset+".png",
    #             dpi=250, bbox_inches='tight')
    plt.show()
    return 

def correlate_vid(frame1,frame2,dx,preset="gap1_ver"):
    dx=np.array(dx)
    corr=np.zeros_like(dx)
    #print("framesize: ",max(dx),frame1.shape)
    lim_x1=0#int(frame1.shape[0]/2-50)
    lim_x2=-1
    if preset=="gap1_ver":
        lim_y1=int(frame1.shape[1]*0.37)
        lim_y2=int(frame1.shape[1]*0.67 + min(0,frame1.shape[1]-max(dx)) )
        lim_x1=int(frame1.shape[0]*0.1)
        lim_x2=int(frame1.shape[0]*0.9)
    elif preset=="gap1_hor":
        lim_y1=int(frame1.shape[1]*0.24)
        lim_y2=int(frame1.shape[1]*0.5 + min(0,frame1.shape[1]-max(dx)) )
        lim_x1=int(frame1.shape[0]*0.36)
        lim_x2=int(frame1.shape[0]*0.84)
    elif preset=="gap3_ver":
        lim_y1=int(frame1.shape[1]*0.22)
        lim_y2=int(frame1.shape[1]*0.65 + min(0,frame1.shape[1]-max(dx)) )
        lim_x1=int(frame1.shape[0]*0.15)
        lim_x2=int(frame1.shape[0]*0.85)
    else:
        lim_y1=int(frame1.shape[1]*0.1)
        lim_y2=int(frame1.shape[1]*0.5 + min(0,frame1.shape[1]-max(dx)) )
        lim_x1=int(frame1.shape[0]*0.1)
        lim_x2=int(frame1.shape[0]*0.9)
    if preset=="gap3_hor":
        lim_x1=100
        lim_x2=-100
    
    if lim_y2-lim_y1 < max(dx):
        print("Warning: no overlap between frames! dx shuld be less than ", lim_y2-lim_y1,
              " but it is ", max(dx))
    # elif lim_y2-lim_y1 < max(dx)*1.1:
    #     print("Warning: almost no overlap between frames! dx shuld be less than ", lim_y2-lim_y1,
    #           " but it is ", max(dx))
    
    frame2=(frame2 [lim_x1:lim_x2 , lim_y1:lim_y2-1]
                -frame2 [lim_x1:lim_x2 , lim_y1+1:lim_y2])
        
        
    frame1=(frame1 [lim_x1:lim_x2 , lim_y1:lim_y2-1+max(dx)]
                -frame1 [lim_x1:lim_x2 , lim_y1+1:lim_y2+max(dx)])
    
    
    
    if preset == "gap1_ver":
        reflection_canceling2 = np.zeros_like(frame2)+1
        reflection_canceling2[105:130,30:50] = 0
        frame2 = frame2*reflection_canceling2
        reflection_canceling1 = np.zeros_like(frame1)+1
        reflection_canceling1[105:130,30:50] = 0
        frame1 = frame1*reflection_canceling1
        
    #shape=(frame1.shape[0],max(dx))
    #frame1=np.hstack((frame1,np.zeros(shape)+np.average(frame1)))
    l=frame2.shape[1]
    for i in range(len(dx)):
        if dx[i]==0:
            corr[i]=0
            
        else:
            corr[i]=np.abs(np.sum(frame1[:,dx[i]:l+dx[i]]*frame2))
    return corr

def panorama_calc(vid,max_cs=3500000,dx_max=34,dx_min=8,preset="gap1_ver"):
    """
    Parameters
    vid : 3d array, you make a panorama out of this

    Returns
    -------
    fr_i : 1d array, frame indexes
    dx_i : pixel distance at each frame
    cs   : 2d array cross correlation strength values (diagnostic, normed)

    """
    vid=np.array(vid,dtype=float)
    bg=vid[0]
    #start=time.time()
    last_frame=bg
    i=0
    fr_i=[]; dx_i=[]; cs=[];
    for frame in vid:
        av=np.average(abs(frame-bg))
        if i!=0 and av>0:
            dx=np.arange(dx_max,dtype=int)+dx_min#*5
            # if preset == "gap1_ver" or preset == "gap1_hor" :
            dx[:max(int(dx_max*(0.4-0.5*i/vid.shape[0])),0)]=0
            dx[min(int(dx_max*(1.2-0.7*i/vid.shape[0])),dx_max):] = 0#*5
            i1=abs(last_frame-bg)
            if preset == "gap3_ver" or preset == "gap1_hor" :
                i2=abs(frame-bg)
            else:
                i2=abs(frame-0.2*bg)
            cross=correlate_vid(i1,i2,dx,preset=preset)
            cs.append(cross)
            dxm=dx[np.argmax(cross)]
            fr_i.append(i); dx_i.append(dxm)
            last_frame=i2
        i=i+1
    
    #print(i,time.time()-start)
    
    #reorganize cs
    cs_temp=np.zeros((len(cs),len(cs[0])))
    for i in range(len(cs)):
        cs_temp[i,:len(cs[i])] = cs[i]
    cs=cs_temp    
    
    
    #print("max cs: ",np.max(cs))
    m=np.max(cs)
    if m<max_cs:
        m=max_cs
    cs=np.array(cs)/m
    #for i in range(len(fr_i)):
        #print(fr_i[i],dx_i[i],'{0:.3f}'.format(max(cs[i])))
    cs=np.array(cs).T
    
    if len(dx_i)<5:
        dx_i=np.zeros_like(dx_i)+int(np.average(dx_i))
    return np.array(fr_i),np.array(dx_i),np.array(cs)

def filter_panorama_calc(vid,fr,dx,cs,plot=True,preset="gap1_hor"):#treshold=0.15
    if preset ==  "gap1_ver":
        tresholdmin= 0.05
    else:
        tresholdmin= 0.011
        

    if len(fr)<35:
        cs2=np.max(cs,axis=0)
        dx2 = np.zeros_like(fr) + np.median(dx[cs2>0.2])
        return np.array(fr),dx2,cs2,np.array(fr)
    
    sumf=[]
    for frame in vid:
        sumf.append(np.sum(frame))
    sumf=sumf/np.max(sumf[:110])
    sumf=(sumf-np.min(sumf))/(1-np.min(sumf))
    
    cs=np.max(cs,axis=0)
    fr2=[];dx2=[];cs2=[]
    if len(fr)>70:
        treshold=np.median(cs[20:])+tresholdmin
    else:
        treshold=np.median(cs[:])+tresholdmin
    #print("cs filter treshold: ",round(treshold,4))
    for i in range(len(fr)-1):
        #print(fr[i], cs[i], cs[i]/max(min((sumf[i]**0.5),1),0.3)>treshold,dx[i]>np.min(dx), dx[i]>dx[i+1]-15)
        if (cs[i]/max(min((sumf[i]**0.1),1),0.22)>treshold 
            and dx[i]>dx[i+1]-20) and dx[i]>np.min(dx): #
            fr2.append(fr[i])
            dx2.append(dx[i])
            cs2.append(cs[i])
    
    if len(dx2)>20:
        dx2= median_filter(dx2, size=7)
        dx2 = ((dx2+savgol_filter(dx2, 6, 2))/2).astype(int)
    
    
    #f1=max(min(fr2)-20,0)
    #f1,f2=get_trigger(vid)
    #f1=f1-2
    #print("trigger: ",f1,f2)
    fr3=np.arange(fr[0],fr[-1])
    #print(dx,dx2)
    if   len(dx2) == 0 and len(dx)<50:
        dx3 = np.zeros_like(fr3)+ np.average(dx[dx != 0])
        
    elif len(dx2) == 1:
        dx3=np.zeros_like(fr3)+dx2
    else:
        interp=scipy.interpolate.interp1d(fr2,dx2,bounds_error=False,fill_value=(dx2[0], dx2[-1]))
        dx3=[]
        for i in fr3:
            dx3.append(int(interp(i)))
        
        if len(dx3)>30:
            dx3 = ((dx3+savgol_filter(dx3, 12, 4))/2).astype(int)
    
    if plot:  
        plt.plot(fr,cs)
        plt.plot(fr2,cs2)    
        plt.plot(fr3,np.array(dx3)/max(dx3),"r.-") 
        if len(dx2) > 0:
            plt.plot(fr2, np.array(dx2)/max(dx2), "b.")
        plt.show()
    
    return fr3,dx3,cs2,fr2
        
def panorama_stack(vid,fri,dxi):
    mid=int(vid[0].shape[1]/2)+85
    pano=vid[fri[0],:,mid-1:mid]
    for i in range(len(fri)):
        pano=np.hstack((pano,vid[fri[i],:,mid-dxi[i]:mid]))
    #pano=np.hstack((pano,vid[-1,:,mid-dxi[-1]:]))
    return pano

def panorama_stack_smooth(vid,fri,dxi,mid):
    dxi=np.array(dxi,dtype=int)
    pano=vid[fri[0],:,mid-1:mid]
    for i in range(len(fri)):
        if i==0:
            smooth_frame=vid[fri[i],:,mid-dxi[i]:mid]
        else:
            grad=np.linspace(0, 1,dxi[i])
            smooth_frame=vid[fri[i],:,mid-dxi[i]:mid]* grad + (1-grad)*vid[fri[i-1],:,mid:mid+dxi[i]]
        pano=np.hstack((pano,smooth_frame))
    #pano=np.hstack((pano,vid[-1,:,mid-dxi[-1]:]))
    return pano


def panorama(shot,preset="gap1_ver",diagplot=False,d_trigger=[0,0],camera=""):
    print("panorama, shot ", shot, preset)
    
    vid, framerate, vid_startframe = load_vid(shot, preset, camera, 
                                              plot=diagplot, d_trigger=d_trigger)
    bg=np.array(vid[0],dtype=float)
    vid_end = vid.shape[0]
    
    if preset=="gap1_ver": #preset is GAP1 Schlieren
        dx_max=int(40/framerate*100000)+15; dx_min=2;
    elif preset=="gap1_hor":
        dx_max=int(50/framerate*100000); dx_min=3
    elif preset=="gap3_hor":
        if shot>500: dx_max=int(25/framerate*100000); dx_min=2
        else: dx_max=int(40/framerate*100000); dx_min=10
    elif preset=="gap3_ver":
        dx_max=min(int(30/framerate*100000),200); 
        dx_min=3#min(int(10/framerate*100000),30)
    else:
        dx_max=min(int(35/framerate*100000),120); 
        dx_min=max(int(15/framerate*100000),6)
        print("dx max",dx_max, dx_min)
    
    # if diagplot:
    #     plt.title("diagnostics, shot "+str(shot)+" "+preset)
    fri0,dxi0,cs=panorama_calc(vid,dx_max=dx_max,dx_min=dx_min,preset=preset)
    dxi0=np.array(dxi0)
    #if preset=="gap1_hor":
    dxi0=np.array((dxi0*1.0)*(dxi0>(dx_min+5)))
    fri,dxi,cs2,fr2=filter_panorama_calc(vid,fri0,dxi0,cs,
                                     plot=diagplot, preset=preset)
    
    print("framerate: ",framerate,vid_startframe)
    if diagplot:
        fri0=np.array(fri0)
        plt.figure(figsize=((6,4)))
        plt.imshow(cs,norm=LogNorm(),aspect='auto')
        plt.plot(fri-1,np.array(dxi)-dx_min)
        
        #dxi0_notmin=np.array((np.array(dxi0)*1.0)*(np.array(dxi0)>(dx_min+5)))
        #dxi0_notmin[dxi0_notmin == 0] = np.nan
        
        plt.plot(fri0-1,dxi0-dx_min,".")
        #print((np.array(dxi0)-dx_min)*(np.array(dxi0)>(dx_min+5)))
        plt.title("Panorama correlations, shot "+str(shot))
        plt.show()
    
    
    
    
    "getting ticks for nonlinear axis"
    #frames=np.linspace(fri[0],fri[-1],num=12,dtype=int)
    framestep=int(framerate/10000) ## place a tick every xy ms
    startframe=(vid_startframe)%framestep-framestep+1
    frames=np.arange(fri[0]-startframe,fri[-1],step=framestep,dtype=int)
    if len(frames)>25:
        framestep=int(framerate/2000) ## place a tick every xy ms
        startframe=(vid_startframe)%framestep-framestep+1
        frames=np.arange(fri[0]-startframe,fri[-1],step=framestep,dtype=int)
    tick_x=[]
    for i in frames:
        tick_x.append(np.sum(dxi[:i-1])+10)
    times=np.round((frames+vid_startframe)*1000/framerate,2)
    #print(frames,tick_x)
        
    
    "Pellet speeds"
    pellet_speeds = []
    for i in range(len(cs2)):
        if fr2[i]< (len(dxi)) and cs2[i]>0.8:
            if fr2[i]>(vid_end)*0.75 or "gap3" in preset:
                pellet_speeds.append(dxi[fr2[i]]*framerate/1000)#*length_pixel(preset,shot))
    if pellet_speeds == []:
        for i in range(len(cs2)):
            if fr2[i]< (len(dxi)) and cs2[i]>0.7:
                pellet_speeds.append(dxi[fr2[i]]*framerate/1000)#*length_pixel(preset,shot))
    
    
    pellet_speed = np.average(pellet_speeds) # px/ms
    pellet_speed_std = np.std(pellet_speeds) 
                        #+ pellet_speed * length_pixel(preset,shot,err=True)) 
                        #Error from calibration
    if len(fri0)<35:
        try:
            pellet_dx = dxi0[cs2>0.35]
            pellet_dx = pellet_dx [pellet_dx>1]
            pellet_dx = pellet_dx [pellet_dx<np.median(pellet_dx)*1.25]
            print(pellet_dx)
            pellet_speed_std = (pellet_speed_std 
                        + pellet_speed * np.std(pellet_dx)/np.average(pellet_dx))
                        #Error if cs2 averaging happened (few frames)
        except:
            print("Error in pellet speed add", pellet_dx)
    print("Pellet",shot,"pano speed: ",round(pellet_speed*length_pixel(preset,shot) ,1), 
          "+-", round((pellet_speed_std*length_pixel(preset,shot)+ pellet_speed *
                      length_pixel(preset,shot)*length_pixel(preset,shot,err=True)) ,1), "m/s")
    
    
    "Panorama stacking"
    fig, ax = plt.subplots(figsize=(22,5))#,dpi=400
    if preset=="gap1_ver":
        pic_mid=int(vid[0].shape[1]*0.65)
        res=panorama_stack_smooth(vid-0.8*bg, fri, dxi,mid=pic_mid)
        res=res-np.min(res)
        vmax=(np.median(res)+2*np.max(res))/3*1.1
        vmin=np.median(res)*0.3
        plt.imshow(res,cmap="gray",vmin=vmin, vmax=vmax)
        
    elif preset=="gap1_hor":
        pic_mid=int(vid[0].shape[1]*0.5)
        res=panorama_stack_smooth(vid-0.8*bg, fri, dxi,mid=pic_mid)
        res=res-np.min(res)+0.07*np.max(res)
        vmax=(np.max(res))*1.1
        vmin=np.min(res)
        plt.imshow(res,cmap="gray",norm=LogNorm(vmin=vmin, vmax=vmax),
                   interpolation="hanning")
        
    elif preset=="gap3_hor":
        pic_mid=int(vid[0].shape[1]*0.48)
        print(vid.shape, fri.shape, dxi.shape)
        res=panorama_stack_smooth(vid-0.8*bg, fri, dxi,mid=pic_mid)
        #res=np.flip(res,axis=1)
        res=res-np.min(res)+0.07*np.max(res)
        #vmax=(np.max(res))*0.95
        #vmin=np.min(res)*2.4
        vmax=(np.median(res)+2*np.max(res))/3*1.1
        vmin=np.median(res)*0.3
        plt.imshow(res,cmap="gray",vmin=vmin, vmax=vmax)
    
    elif preset=="gap3_ver":
        pic_mid=int(vid[0].shape[1]*0.5)
        res=panorama_stack_smooth(vid-0*bg, fri, dxi,mid=pic_mid)
        res=res-np.min(res)+0.07*np.max(res)
        vmax=(np.max(res))*1.1
        vmin=np.min(res)
        plt.imshow(res,cmap="gray",norm=LogNorm(vmin=vmin, vmax=vmax))
        
    else:
        pic_mid=int(vid[0].shape[1]*0.5)
        res=panorama_stack_smooth(vid-0.8*bg, fri, dxi,mid=pic_mid)
        res=res-np.min(res)
        vmax=(np.max(res))
        vmin=np.min(res)
        plt.imshow(res,cmap="gray",vmin=vmin, vmax=vmax)
    #print("min/max px vid: ",np.min(res),int(np.max(res)),int(np.median(res)))
           
        
    #ax.axis('off')
    plt.title("Panorama, shot #"+str(shot)+" "+preset)
    
    x = np.array([1, 1.5, 3])
    ax.yaxis.set_ticks([])
    ax.xaxis.set_ticks(tick_x)
    ax.xaxis.set_ticklabels(times)
    ax.spines[['left','right', 'top','bottom']].set_visible(False)
    plt.xlabel("time (ms)")
    if preset[:4]=="gap3" and res.shape[1]/res.shape[0]>10:
        plt.xlim(res.shape[1]-10*res.shape[0],res.shape[1])
    #plt.savefig("out/"+preset+"_pano_"+str(shot)+".png", dpi=250, bbox_inches='tight')
    plt.savefig("/home/vavrik/git_repositories/Schlieren/out/"+
                "SPI_{:05d}_pano".format(shot)+"_"+preset+".png", dpi=250, bbox_inches='tight')
    try:
        plt.savefig("/data/SPI/Processed_data/database/"+
                 "SPI_{:05d}/".format(shot)+"SPI_{:05d}_pano".format(shot)+
                 "_"+preset+".png", dpi=250, bbox_inches='tight')
    except:
        print("no acces to processed database")
        pass
    plt.show()
    
    print("\n")
    
    sumf=[]
    for frame in vid:
        sumf.append(np.sum(frame))
    # sumf = np.sum(vid,axis=(1,2))
    sumf=sumf/np.max(sumf[:110])
    vid_start = 0
    return outdata(res,framerate, shot, preset, fri,fr2, dxi, cs2,cs,
                   startframe, vid_start,vid_end, pellet_speed, 
                   pellet_speed_std, sumf)

def akos_speeds_1500():
    shots_8s =  [1572, 1572, 1573, 1573, 1574, 1574, 1575, 1575] 
    speeds_8s = [679.47, 697.32, 641.39, 688.38, 588.67, 656.04, 615.03, 647.52]
    shots_0 = [1467,1486,1487]
    speeds_0 = [663.36, 568.18, 527.17]
    shots_8 = [1521,1522,1527]
    speeds_8 = [691.18, 667.76, 632.61]
    
    plt.plot(shots_8s,speeds_8s,"o",label="WC 8s")
    plt.plot(shots_8,speeds_8,"o",label="WC 8")
    plt.plot(shots_0,speeds_0,"o",label="WC 0")
    plt.legend()
    plt.xlabel("shot")
    plt.ylabel("pellet velocity (m/s)")
    plt.savefig("/home/vavrik/git_repositories/Schlieren/out/akos_speeds_1500.png", dpi=250, bbox_inches='tight')
    plt.show()

if __name__=="__main__":
    t0=time.time()
    # akos_speeds_1500()
    
    shots = [1571,1573] #1707 1all_shots[-43:-30]#[1020] ##np.random.choice(all_shots[-43:],10)  # all_shots[-43:] #all_shots[-10:] #np.random.choice(all_shots,3)#  # #  #
    # speeds = []
    # speeds_px = []
    # speedshots = []
    
    for shot in shots:
        for preset in ["gap3_hor"]:#
            #"gap1a","gap1_hor","gap1_ver" ,"gap1h""gap3_ver", "gap1i",,"gap1d"
            d_trigger=[0,0]
            #if preset == "" and shot == 1020: d_trigger=[0,0]
            
            try:
                # load_vid(shot, preset, plot=True)
                # save_snap(shot,6,preset=preset,do_trigger=False)#,enhance=1)
                animate_pellet(shot,preset=preset, forma = ".mp4")
                # animate_pellet(shot,preset=preset, forma = ".mp4",d_trigger=[0,900])
                out=panorama(shot,preset=preset,diagplot=True,d_trigger=d_trigger)#
                # speedshots.append(shot)
                # speeds_px.append(out.pellet_speed)
                # speeds.append(np.round(out.pellet_speed*length_pixel(preset,shot),2))
                # print("shot, speed: ",shot, out.pellet_speed)
                # savefile("/home/vavrik/git_repositories/Schlieren/panodata/"
                #           +str(shot)+"_"+out1.diag+".panodata", out1)
            except Exception as error: 
                exc_type, exc_obj, exc_tb = sys.exc_info()
                #save_snap(shot,40,preset=preset,do_trigger=False)
                print("error, line", exc_tb.tb_lineno, ":", error, "shot ",shot, preset) 
                pass
        # print(speedshots, speeds_px, speeds)
        #save_snap(shot,-16,preset="gap3_ver",do_trigger=True)
        #ani = animate_pellet(shot,preset="gap3_hor")
        #panorama(shot,preset="gap3_ver" ,diagplot=True )
        #ani = animate_pellet(shot,preset="gap3_hor")
        #try:#434 ,diagplot=True
        #panorama(shot,preset="gap1_ver" ) # ,diagplot=True 
        
        
    print("Total time: ", time.time()-t0)
    



    
    
    
    
    