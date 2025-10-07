import glob
from skimage.transform import resize
from panorama import outdata, load_vid, loadfile
import pickle
from scipy.signal import savgol_filter
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
#from skimage import filters
#import scipy.optimize
#import pandas as pd
#import time


SCRIPT_DIR = r'/home/feinda/git_repositories/opd_control'
sys.path.append(SCRIPT_DIR)
import opd_control

SCRIPT_DIR = r'/home/vavrik/git_repositories/dms_shutter_analysis'
sys.path.append(SCRIPT_DIR)
from defines import schl_data
from defines import lang, ds_shots, dw_shots, shots_l, shots_s, fr_shots
from defines import all_shots, new_shots, length_pixel
# conda install xmltodict



def check_tube_rot(shot=365):
    data = schl_data(shot)
    tube_deg = data.tube_rot()
    rotated = ndimage.rotate(data.bg, tube_deg)
    plt.imshow(rotated[60:230, 100:150])
    plt.show()


def check_pellet_pos(shot=365, im_i=192):
    data = schl_data(shot)
    x, y = data.get_pellet_pos(im_i)
    print(x, y)
    plt.plot([x-40, x], [y, y+40], "ro")
    plt.imshow(data.data[im_i])
    plt.show()


def plot_turbulences_gap13(shot=505):
    gap1 = schl_data(shot, camera='phot9_avi')
    gap3 = schl_data(shot, camera='phot5_avi')
    gap1.get_turbulence()
    gap3.get_turbulence()
    plt.figure(figsize=(10, 5), dpi=200)
    plt.plot(gap1.avgdiff, "r", label="gap1")
    plt.plot(gap3.avgdiff, "g", label="gap3")
    plt.title("variance of difference of consecutive frames, shot #"+str(shot))
    plt.xlabel("frames")
    plt.legend()
    plt.savefig("out/"+str(shot)+"_GAP13_var.png")

def pellet_trigger_dimming(data, trigger=0.8):
    trigs = np.flatnonzero((data[:-1] < trigger) & (data[1:] > trigger))+1
    try:
        return trigs[-1]
    except:
        return -1


def get_velocity(shot):
    from spi_analysis import fill_database
    fill_database.spidata.connect()
    cursor = fill_database.spidata.make_cursor(
        "SELECT es_{column} FROM {table} WHERE es_pellet_number = %s AND published=1",
        (shot,), 'velocity')
    result = float(cursor.fetchone()[0])
    cursor.close()
    return result


def process_dimmings():
    try:
        ds_sch
        ds_shad
        print("Darkshell datafiles already loaded")
    except NameError:
        ds_shots, t_ds_sch, ds_sch, t_ds_shad, ds_shad = load_darkshell(
            plot=True)
    try:
        dw_sch
        dw_shad
        print("Darkwaist datafiles already loaded")
    except NameError:
        dw_shots, t_dw_sch, dw_sch, t_dw_shad, dw_shad = load_darkwaist(
            plot=True)

    print("Darkshell")
    ds_integ = []
    ds_tdust = []
    ds_speeds = []
    plt.figure(figsize=(8, 4), dpi=220)
    for i in range(len(ds_shots)):  # 1):#
        ti = t_ds_sch[i][30:]
        si = savgol_filter(ds_sch[i], 60, 4)[30:]  # ds_sch[i]
        si = si/np.average(si[:50])
        dti = int(0.2/(ti[1]-ti[0]))
        trig = pellet_trigger_dimming(si)
        t0 = ti[trig]
        integ = np.trapz(si[:trig-dti], (ti-t0)[:trig-dti])
        peak_dust = ti[np.argmax(-si[:trig-dti])]
        print(integ, t0-peak_dust)
        ds_integ.append(integ)
        ds_tdust.append(t0-peak_dust)
        plt.plot((ti-t0), si, "blue", lw=integ**2*1.1)

        ds_speeds.append(get_velocity(ds_shots[i]))
    plt.plot([], [], "blue", label=" Darkshell")

    print("Darkwaist")
    dw_integ = []
    dw_tdust = []
    dw_speeds = []
    for i in range(len(dw_shots)):
        print(dw_shots[i])
        ti = t_dw_sch[i][30:]
        si = savgol_filter(dw_sch[i], 60, 4)[30:]
        si = si/np.average(si[:50])
        dti = int(0.2/(ti[1]-ti[0]))
        trig = pellet_trigger_dimming(si)
        t0 = ti[trig]
        integ = np.trapz(si[:trig-dti], (ti-t0)[:trig-dti])
        # peak_pellet=ti[np.argmax(si[trig-dti:])+trig-dti]
        peak_dust = ti[np.argmax(-si[:trig-dti])]
        print(integ, t0-peak_dust)
        dw_integ.append(integ)
        dw_tdust.append(t0-peak_dust)
        plt.plot((ti-t0), si, "red", lw=integ**2*1.1)

        dw_speeds.append(get_velocity(dw_shots[i]))
    plt.plot([], [], "red", label="Darkwaist")
    plt.title("Dimming, Schlieren")
    plt.legend()
    plt.xlabel("Time [ms]")
    plt.ylim(0, 1.5)
    plt.xlim(-1.3, 0.5)
    plt.savefig("out/dimming_Schlieren.png", dpi=220)

    plt.figure(figsize=(5, 4))
    plt.plot(ds_tdust, ds_integ, "b.", label="Darkshell")
    plt.plot(dw_tdust, dw_integ, "r.", label="Darkwaist")
    plt.xlabel("Time delay of dust [ms]")
    plt.ylabel("Time-intergated relative dimming [ms]")
    plt.title("Dimming data from Schlieren")
    plt.legend()
    plt.savefig("out/dust_integ-dt.png", dpi=220)

    plt.figure(figsize=(5, 4))
    plt.plot(ds_speeds, ds_integ, "b.", label="Darkshell")
    plt.plot(dw_speeds, dw_integ, "r.", label="Darkwaist")
    plt.xlabel("Speed of pellet [m/s]")
    plt.ylabel("Time-intergated relative dimming [ms]")
    plt.title("Dimming data from Schlieren vs speed")
    plt.legend()
    plt.savefig("out/dust_integ-speed.png", dpi=220)

    plt.figure(figsize=(5, 4))
    plt.plot(ds_speeds, ds_tdust, "b.", label="Darkshell")
    plt.plot(dw_speeds, dw_tdust, "r.", label="Darkwaist")
    plt.ylabel("Time delay of dust [ms]")
    plt.xlabel("Speed of pellet [m/s]")
    plt.title("Dimming data from Schlieren")
    plt.legend()
    plt.savefig("out/dust_dt-speed.png", dpi=220)

    plt.figure(figsize=(5, 4))
    plt.plot(np.array(ds_tdust), np.array(ds_integ) /
             np.array(ds_speeds), "b.", label="Darkshell")
    plt.plot(np.array(dw_tdust), np.array(dw_integ) /
             np.array(dw_speeds), "r.", label="Darkwaist")
    plt.xlabel("Time delay of dust [ms]")
    plt.ylabel("Time-intergated relative dimming [ms]")
    plt.title("Dimming data from Schlieren")
    plt.legend()
    plt.savefig("out/dust_integ-s-dt.png", dpi=220)


def no_border_image(data, frameno):
    '''
    Parameters
    data : 3d array pf images
    frameno : int framenumber

    Saves a cropped png image of the frame without borders or axes
    '''
    im = data[frameno, 20:320, 150:400]
    fig = plt.figure()
    fig.set_size_inches((2.5, 3))
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    fig.add_axes(ax)
    # plt.set_cmap('hot')
    ax.imshow(im)
    plt.savefig("test"+str(frameno)+".png", dpi=100)

def line_minmax(shot, preset="gap1e_ver", camera="", d_trigger=[0,0]):
    vid, framerate, startframe = load_vid(shot, preset, camera,d_trigger=d_trigger)
    vid_len=vid.shape[0]
    
    if preset=="gap1e_ver":
        vid=np.array(vid[:, 230:260, 70:160],dtype="float")
    
    contrast = np.zeros(vid_len)
    for i in range(vid_len):
        contrast[i] = np.max(vid[i]-vid[0])-np.min(vid[i]-vid[0]) #-vid[0]
        # contrast[i] = np.max(vid[i])-np.min(vid[i])
        
    t_ax = (np.arange(vid_len)+startframe)/framerate*1000 #ms
    
    plt.plot(t_ax[1:],contrast[1:])
    plt.plot(t_ax[1:],savgol_filter(contrast[1:], 40,3))
    plt.title("Contrast in Gap1e Schlieren "+str(shot))
    plt.xlabel("time (ms)")
    plt.ylim((40,90))
    plt.grid()
    plt.savefig("/home/vavrik/git_repositories/Schlieren/out/contrast_"+
                str(shot)+"_"+preset+".png", dpi=250, bbox_inches='tight')
    plt.show()
    return contrast[1:]

"Panodata processing"
# length_pixel=0.308 #mm/pixel, for GAP1 schlieren needs to be cvaliberated


def load_panodata(path="panodata/"):
    '''
    Panodatas objects:
        class outdata:
            def __init__(self, framerate, shot, diag, frames, dxi, csi):
                self.shot=shot  #Shotnumber
                self.framerate=framerate
                self.diag=diag  #Short diagnostic data, eg. "gap1_ver"
                self.frames=frames #Frame array
                self.dxi=dxi #moving of stuff in frame
                self.px_per_ms = dxi*framerate/1000
                self.csi=csi #max of cross correlation per frame
                self.pano
    '''
    panodatas = []
    for filename in glob.glob(os.path.join(path, '*.panodata')):
        with open(os.path.join(os.getcwd(), filename), 'rb') as f:
            a = pickle.load(f)
            print(filename, a, type(a))
            panodatas.append(a)
    return panodatas


def plot_velocities(panodata, preset="gap1_ver", plot_ds=True, plot_dw=True):
    print("px length", preset, length_pixel(preset,panodata[0].shot))
    for data in panodata:
        if data.shot not in [380, 484, 485, 486, 488]:
            if preset in str(data.diag):
                # plt.plot(data.frames,data.csi)
                if data.shot in dw_shots and plot_dw:
                    # plt.plot((np.arange(len(data.dxi))+1)/data.framerate*1000,
                    # data.dxi*data.framerate/1000*length_pixel(preset,data.shot),
                    plt.plot(np.array(data.frames)/data.framerate*1000,
                             data.dxi[np.array(data.frames)-1] *
                             data.framerate/1000*length_pixel(data.diag,data.shot),
                             ".", color="red", alpha=0.15, markersize=9)
                elif data.shot in ds_shots and plot_ds:
                    plt.plot(np.array(data.frames)/data.framerate*1000,
                             data.dxi[np.array(data.frames)-1] *
                             data.framerate/1000*length_pixel(data.diag,data.shot),
                             ".", color="tab:blue", alpha=0.07, markersize=9)
                elif plot_dw and plot_ds:
                    plt.plot(np.array(data.frames)/data.framerate*1000,
                             data.dxi[np.array(data.frames)-1] *
                             data.framerate/1000*length_pixel(data.diag,data.shot),
                             ".", color="grey", alpha=0.04, markersize=9)
                if lang == "hun":
                    plt.xlabel("idő (ms)")
                    plt.ylabel("sebesség (m/s)")
                    plt.title(
                        "Pellet & porfelhő sebességek panorámákból "+preset)
                else:
                    plt.xlabel("time (ms)")
                    plt.ylabel("speed (m/s)")
                    plt.title("pellet & dust speeds from panorama "+preset)
    if plot_dw:
        plt.plot([], "o", color="red", alpha=0.5, label="Darkwaist")
    if plot_ds:
        plt.plot([], "o", color="tab:blue", alpha=0.5, label="Darkshell")
    if lang == "hun" and plot_dw and plot_ds:
        plt.plot([], "o", color="grey", alpha=0.5, label="Egyéb")
    elif plot_dw and plot_ds:
        plt.plot([], "o", color="grey", alpha=0.5, label="Other")
    plt.legend()
    plt.xlim((0.15, 1.4))
    plt.ylim((100, 1700))
    x = np.linspace(0.01, 2)
    plt.plot(x, 500/(x+0.0))
    if plot_dw and plot_ds:
        plt.savefig("out/pano_velocities_"+preset+".png", dpi=350)
    elif plot_ds:
        plt.savefig("out/pano_velocities_ds_"+preset+".png", dpi=350)
    elif plot_dw:
        plt.savefig("out/pano_velocities_dw_"+preset+".png", dpi=350)
    # plt.savefig("out/pano_velocities_fit.png",dpi=350)
    plt.show()


def plot_velo_meeting(panodata, preset="gap1_ver"):
    print(len(panodata))
    alpha = 0.15/len(panodata)**0.6
    for data in panodata:
        # if data.shot not in [486,488]:
        if preset in str(data.diag):
            print(min(data.csi))
            i = 0
            for frame in data.frames:
                s1 = 0
                t1 = frame/data.framerate*1000
                v = data.dxi[frame-1]*data.framerate/1000*length_pixel(preset,data.shot)
                t0 = -1
                s0 = (s1-v*(t1-t0))
                if data.csi[i] > 0.0 and t1 > 0.1:
                    if data.shot in dw_shots:
                        plt.plot([t0, t1], [s0, s1], "-",
                                 color="red", alpha=alpha)
                    elif data.shot in ds_shots:
                        plt.plot([t0, t1], [s0, s1], "-",
                                 color="tab:blue", alpha=alpha)
                    else:
                        plt.plot([t0, t1], [s0, s1], "-",
                                 color="grey", alpha=alpha)
                i = i+1

            # plt.plot(data.frames,data.csi)

    if lang == "hun":
        plt.xlabel("idő (ms)")
        plt.ylabel("Út hátrafelé (mm)")
        plt.title("pellet & felhő útjai panorámákból "+preset)
    else:
        plt.xlabel("time (ms)")
        plt.ylabel("distance back (mm)")
        plt.title("pellet & dust travels from panorama "+preset)

    plt.plot([], "-", color="red", alpha=0.5, label="Darkwaist")
    plt.plot([], "-", color="tab:blue", alpha=0.5, label="Darkshell")
    plt.plot([], "-", color="grey", alpha=0.5, label="Other")
    plt.legend()
    plt.xlim((-1, 1))
    plt.ylim((0, -1100))
    plt.savefig("out/pano_velocities_meet_"+preset+".png", dpi=350)
    plt.show()

def plot_all_as_one(panodata, diag="gap1_hor"):
    ims = []
    for data in panodata:
        if diag in str(data.diag):
            dim = np.sum(data.pano, 0)
            dim = dim/max(dim)
            trig = pellet_trigger_dimming(dim)
            print(data.shot, data.pano.shape, trig)
            if trig != -1:
                ims.append(
                    resize(data.pano[:, 50:trig+50], (240, 2400), order=3))
            else:
                print("No trigger on shot", data.shot)

    fig, ax = plt.subplots(figsize=(20, 5))
    avg_im = np.average(ims, 0)
    plt.imshow(avg_im, cmap="gray")
    ax.yaxis.set_ticks([])
    ax.xaxis.set_ticks([])
    plt.title("Composite image of all pellets, "+diag)
    ax.spines[['left', 'right', 'top', 'bottom']].set_visible(False)
    #plt.xlabel("time (ms)")
    plt.savefig("out/allpellets_"+diag+".png", dpi=250, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(20, 5))
    std_im = np.std(ims, 0)
    plt.imshow(std_im/avg_im)
    ax.yaxis.set_ticks([])
    ax.xaxis.set_ticks([])
    plt.title("Relative deviation of composite image of all pellets, " + diag)
    ax.spines[['left', 'right', 'top', 'bottom']].set_visible(False)
    #plt.xlabel("time (ms)")
    plt.savefig("out/allpellets_std_"+diag+".png",
                dpi=250, bbox_inches='tight')
    plt.show()

def compare_pellets(panodata,typ,diag,x_ax_typ ="time"):
    """
    typ both contains what pellet shots to plot:
        ds - Darkshell
        dw - Darkwaist
        ftube - Small and large flighttube
        fr - French
        
    and what data to plot:
        cs - cross correlation maximum value
        dim - relative intensity
        
    for example "ds-dw-fr-cs"

    """
    speeds = loadfile("panospeed.data")
    
    for data in panodata:
        if diag in str(data.diag):
            color = False;
            if "ftube" in typ:
                if data.shot in shots_l: color = "tab:blue"; alpha = 0.25
                if data.shot in shots_s: color = "tab:orange"; alpha = 0.25
            if "ds" in typ:
                if data.shot in ds_shots: 
                    color = "blue"; alpha = 0.11
                    if diag in ["gap1g","gap1h"]: alpha=0.25
            if "dw" in typ:
                if data.shot in dw_shots: color = "red"; alpha = 0.35
            if "fr" in typ:
                if data.shot in fr_shots: color = "tab:green"; alpha = 0.9
                
            if color:
                sumf = data.dimming; #print(sumf)
                cs=np.max(data.fullcs, axis=0)
                if "cs" in typ:  y_data= cs
                if "dim" in typ: y_data= sumf
                # if len(y_data)>113:
                #     y_data = savgol_filter(y_data, 13,2)
                
                #data.pellet_speed*length_pixel(diag,data.shot)
                if x_ax_typ == "dist": 
                    speed1 = speeds[data.shot,:,0]
                    speed = np.mean(speed1[speed1>0.1])
                    if speed<1: 
                        speed = np.average(opd_control.pellet_velocity(data.shot)[0:3])
                    
                    x_ax = (np.arange(len(y_data)))/data.framerate*speed #-np.argmin(sumf)
                elif x_ax_typ == "time": 
                    if "gap3" in diag:
                        x_ax = (np.arange(len(y_data))-np.argmin(sumf))/data.framerate*1000
                    else:
                        x_ax = (np.arange(len(y_data)))/data.framerate*1000#*speed/speed
                else: #norm
                    if "dim" in typ and x_ax_typ == "norm": 
                        # y_data = y_data[:np.argmax(cs)+15]
                        l = np.argmin(sumf[25:])+25
                        y_data = y_data[:int(1.15*l)]
                    x_ax = (np.arange(len(y_data)))/(len(y_data)-1)
            
                plt.plot(x_ax,y_data,color=color, alpha = alpha)
                
                
    if "ftube" in typ: 
        if lang == "hun":
            plt.plot([], label="Nagy repülési cső",color="tab:blue")    
            plt.plot([], label="Kis repülési cső",color="tab:orange")
        else:
            plt.plot([], label="Large flighttube",color="tab:blue")    
            plt.plot([], label="Small flighttube",color="tab:orange") 
    if "fr" in typ:
        if lang == "hun":
            plt.plot([], label="Francia recept",color="tab:green")
        else: 
            plt.plot([], label="French method" ,color="tab:green")
    if "ds" in typ:
        plt.plot([], label="Darkshell",color="blue")
    if "dw" in typ:
        plt.plot([], label="Darkwaist",color="red")
    
    if x_ax_typ == "dist": 
        plt.xlabel("distance to pellet (m)"); 
        #plt.xlim(-0.4,0.1);
        #if diag == "gap3_ver": plt.xlim(-2.1,0.15);
    elif x_ax_typ == "time": 
        plt.xlabel("time (ms)"); 
        #plt.xlim(0,2.5);
        if "gap3" in diag: plt.xlim(-1.2,0.4);
    else: #norm
        if lang == "hun": plt.xlabel("Normált idő (kezdet és pellet vég aránya)")
        else:             plt.xlabel("Normalized time (fraction of start to pellet end)"); 
        plt.xlim(0,1);
    
    #plt.xlim(-1.2,0.6)
    if "cs" in typ: 
        if lang == "hun":
            plt.ylabel("Keresztkorreláció")
            plt.title("Keresztkorreláció "+preset)
        else:
            plt.ylabel("Cross-correalation strength"); 
            plt.title("Cross-correalation strengths, "+diag)
        plt.ylim(0,1)
    if "dim" in typ:
        if lang == "hun":
            plt.ylabel("Relatív intenzitás"); 
            plt.title("Relatív intenzitások, "+diag)
        else:
            plt.ylabel("Relative intensity"); 
            plt.title("Relative intensities, "+diag)
        plt.ylim(0.0,1.1)
        if diag == "gap1_ver": plt.ylim(0.0,1.25)
    if diag == "gap1_ver":
        plt.legend(fontsize="8",loc=2)
    else: plt.legend(fontsize="8")
    if x_ax_typ == "dist":
        plt.savefig("out/compare "+typ+" "+diag+" d_ax.png", dpi=250, bbox_inches='tight')
    elif x_ax_typ == "time":
        plt.savefig("out/compare "+typ+" "+diag+" t_ax.png", dpi=250, bbox_inches='tight')
    else: plt.savefig("out/compare "+typ+" "+diag+" norm_ax.png", dpi=250, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # line_minmax(1707,d_trigger=[0,1500])
    line_minmax(1708,d_trigger=[0,1200])
    
    vid, framerate, startframe = load_vid(1708, preset="gap1e",d_trigger=[0,1800])
    cut = vid[:, 230:260, 70:160]
    plt.imshow(np.array(cut[500],dtype="float"),vmin=0,vmax=130)
    plt.show()
    plt.imshow(np.array(np.array(cut[500],dtype="float")-cut[0],dtype="float"),vmin=-10,vmax=13)
    plt.show()
    
    smo = ndimage.gaussian_filter(np.array(cut[500],dtype="float")
                                  -cut[0],1)
    # plt.imshow(np.array(smo,dtype="float"),vmin=-9,vmax=10)
    # plt.show()
    
    plt.imshow(np.array(vid[500],dtype="float"),cmap="gray",vmin=30,vmax=180)
    plt.show()
    
    #a = load_panodata() 
    # try:
    #     print(len(a))
    # except:
    #     a = load_panodata()
        
    
    # for data in a:
    #    if data.shot == 1020 and data.diag in ["gap3_ver","gap3_hor"]: 
    #        t_ax= (np.arange(len(data.dimming))-np.argmin(data.dimming))/data.framerate*1000
    #        plt.plot(t_ax,data.dimming); plt.xlim(-3.0,0.2);  #lt.ylim(0.78,1)
    # plt.show()
    
    # lang="hun"
    # compare_pellets(a,"ds-fr-dim","gap1g", x_ax_typ="norm")
    # compare_pellets(a,"ds-fr-dim","gap1g", x_ax_typ="dist")
    # compare_pellets(a,"ds-fr-cs","gap1g", x_ax_typ="time")
    # compare_pellets(a,"ds-dw-fr-dim","gap1_hor", x_ax_typ="norm")
    
    # compare_pellets(a,"ftube-fr-dim","gap3_hor", x_ax_typ="time")
    # compare_dimmings(a,shots_l,[],"gap3_ver",typ="dim", x_ax_typ="norm")
    # compare_dimmings(a,shots_l,[],"gap3_hor",typ="dim", x_ax_typ="norm")
    
    # compare_dimmings(a,shots_l,shots_s ,"gap3_ver")
    # compare_dimmings(a,shots_l,shots_s ,"gap3_ver",typ="dim")
    # compare_dimmings(a,shots_l,shots_s ,"gap3_hor")
    # compare_dimmings(a,shots_l,shots_s ,"gap3_hor",typ="dim")
    # compare_dimmings(a,shots_l,shots_s ,"gap3_ver",x_dist=True)
    # compare_dimmings(a,shots_l,shots_s ,"gap3_ver",typ="dim",x_dist=True)
    # compare_dimmings(a,shots_l,shots_s ,"gap3_hor",x_dist=True)
    # compare_dimmings(a,shots_l,shots_s ,"gap3_hor",typ="dim",x_dist=True)
    
    
    # plot_velocities(a[:])
    # plot_velocities(a[:],"gap1_hor")
    # plot_velocities(a[:],"gap1_ver",False)
    # plot_velocities(a[:],"gap1_ver",True,False)
    # plot_velocities(a[:],"gap1")
    # plot_velocities(a[:],"gap1",False)
    # plot_velocities(a[:],"gap1",True,False)
    # plot_velo_meeting(a[:],"gap1")
    # plot_pano_cs(a[:],"gap1")
    
    # plot_all_as_one(a,"gap3_hor")
    # plot_all_as_one(a,"gap3_ver")
    # plot_all_as_one(a)
    # plot_all_as_one(a,"gap1_ver")

    # plot_velo_meeting(a[:])
    # plot_velo_meeting(a[:],"gap1_hor")
    # plot_pano_dimmings(a[:])
    # plot_pano_dimmings(a[:],"gap1_ver",True)
    # plot_pano_dimmings(a[:],"gap1_hor")
    # plot_pano_dimmings(a[:],"gap1_hor",True)
    # plot_pano_cs(a[:])
    # plot_pano_cs(a[:],"gap1_ver",False)
    # plot_pano_cs(a[:],"gap1_hor")
    # plot_pano_cs(a[:],"gap1_hor",False)
    # plot_pano_cs_dim(a[:])

    
    # plot_velocities(a[:],"gap3_ver")
    # plot_velocities(a[:],"gap3_hor")
    # plot_velocities(a[:],"gap3_ver",False)
    # plot_velocities(a[:],"gap3_ver",True,False)

    # plot_pano_dimmings(a[:],"gap3_ver",typ="large_flighttube")
    # plot_pano_dimmings(a[:],"gap3_ver",True,typ="large_flighttube")
    # plot_pano_dimmings(a[:],"gap3_hor",typ="large_flighttube")
    # plot_pano_dimmings(a[:],"gap3_hor",True,typ="large_flighttube")
    # plot_pano_cs(a[:],"gap3_ver",typ="large_flighttube")
    # plot_pano_cs(a[:],"gap3_ver",False,typ="large_flighttube")
    # plot_pano_cs(a[:],"gap3_hor",typ="large_flighttube")
    # plot_pano_cs(a[:],"gap3_hor",False,typ="large_flighttube")