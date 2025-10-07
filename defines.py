#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  9 12:56:07 2024

@author: vavrik
"""

import sys
import numpy as np
from scipy.signal import savgol_filter
from scipy import ndimage

SCRIPT_DIR = r'/home/vavrik/git_repositories/dms_shutter_analysis'
sys.path.append(SCRIPT_DIR)
import read_photron_tiff


lang = "eng"#"hun"  

shots_l= [957,959,960,961,966,977,980,988,991,992,993,995,997,998,1004,
          1005,1006,1009,1010,1011] #958
shots_s= [822,846,847,848,853,854,855,857,859,887,888,889,893,894,895,897,
          900,940,941,942,947]


ds_shots = [
    368,416,418,421,428,434,435,436,462,463,464,466,472,
    494,497,498,499,822, 846, 847, 848, 853, 854, 855, 857, 859, 887, 888, 889, 893, 894, 895,
    895, 897, 900, 940, 941, 942, 947, 957, 958, 959, 960, 961, 966, 
    977, 980, 988,991,992,993, 995, 997, 998, 1004,1005,1006,1009,
    1010, 1011,1087,1093,1094,1096, 1097,1099,1100,1101,1102,1103,1104,1105]

dw_shots = [312,313,314,334,350,364,365,369,371,383,383,384,385,386,
            422,425,426,427]

fr_shots = [1020,1022,1024,1108,1109,1110,1111,1113,1116,1118,1120]

all_shots= [364, 365, 366, 368, 369, 370, 371, 374, 383, 384, 385, 386, 399,
            416, 418, 421, 422, 425, 426, 427, 428, 434, 435, 436, 439, 439,
            440, 442, 462, 463, 464, 466, 472, 494, 497, 498, 499, 822, 846,
            847, 848, 853, 854, 855, 857, 859, 887, 888, 889, 893, 894, 895,
            895, 897, 900, 940, 941, 942, 947, 957, 958, 959, 960, 961, 966, 
            977, 980, 988, 991, 992, 993, 995, 997, 998, 1004,1005,1006,1009,
            1010,1011,1087,1093,1094,1096,1097,1099,1100,1101,1102,1103,1104,
            1105,1108,1109,1110,1111,1113,1116,1118,1120] #860, 896,362,
new_shots= np.arange(300,400)

all_presets=["gap1_ver","gap1_hor","gap3_ver","gap3_hor",
             "gap1a","gap1b","gap1c","gap1d","gap1e","gap1f","gap1g","gap1h"]

def length_pixel(preset,shot=10000,err=False):
    if shot<1028:
        if preset=="gap1_ver":
            if err: return 0.003/0.312 
            return 0.316 #mm/pixel, for GAP1 schlieren
            # 0.310 0.314 0.309 0.313 0.320 0.320 0.313
        if preset=="gap1_hor":
            if err: return 0.004/0.233
            return 0.233 #mm/pixel, for GAP1 shadow
            # 0.229 0.236 0.235
    if preset=="gap3_ver":
        if shot > 955: #wide flight tube
            if err: return 0.004/0.21
            return 0.21 #mm/pixel, for GAP3 shadow
        if shot > 370:
            if err: return 0.004/0.1752
            return 0.170 #mm/pixel, for GAP3 shadow
            # 0.171 0.177 0.169 0.172 0.168 0.169 0.167
        else:
            if err: return 0.003/0.151
            return 0.151 #mm/pixel, for GAP3 shadow
            # 0.150 0.152
    if preset=="gap3_hor":
        if shot > 985: #wide flight tube, shadowgraphy
            if err: return 0.001/0.273
            return 0.273 #0.273 0.272 0.275 0.274 0.273 0.2723 0.2733 0.2723 0.2726 0.272 
        if shot > 955: #wide flight tube
            if err: return 0.004/0.28
            return 0.278 #mm/pixel, for GAP3 schlieren/new shadow
        if shot > 500:
            if err: return 0.003/0.337
            return 0.347 #mm/pixel, for GAP3 schlieren
            #0.357 0.337
        else:
            if err: return 0.004/0.168
            return 0.168 #mm/pixel, for GAP3 shadow
    if shot>=1028:
        if preset == "gap1d":
            if shot > 1400:
                if err: return 0.006/0.223
                return 0.2235
        if preset == "gap1h":
            if shot > 1056:
                if err: return 0.002/0.168
                else: return 0.168 #0.166 0.169 0.167 0.167 0.171 0.169 0.163 0.171 #Schlieren
            else:
                if err: return 0.001/0.179
                else: return 0.179 #0.179 0.178 0.180 0.180 0.179 0.178 0.179 0.180 0.181 #Shadowgraphy
        if preset == "gap1e":
            if shot > 1000:
                if err: return 0.006/0.213
                else: return 0.213 #0.208 0.208 0.208 0.208 0.208 0.21 0.208 0.211 0.22 0.217 0.221 0.222 0.22
        if preset == "gap1i":
            if shot > 1000:
                if err: return 0.006/0.213
                else: return 0.213 #0.208 0.208 0.208 0.208 0.208 0.21 0.208 0.211 0.22 0.217 0.221 0.222 0.22
        if preset == "gap1i_hor":
            if shot > 1400:
                if err: return 0.015
                else: return 0.2275
        if preset == "gap1g":
            if shot > 1000:
                if err: return 0.006/0.213
                else: return 0.213 #0.208 0.208 0.208 0.208 0.208 0.21 0.208 0.211 0.22 0.217 0.221 0.222 0.22
        if preset == "gap1a":
            if shot > 1400:
                if err: return 0.006/0.1551
                return 0.1551
            elif shot > 1000:
                if err: return 0.003/0.218
                else: return 0.218 #0.166 0.169 0.167 0.167 0.171 0.169 0.163 0.171 0.172 0.168 
    return False


class schl_data():
    def __init__(self, shot=None, camera='phot9'):
        self.shot = shot
        self.photron_data = read_photron_tiff.photron_data(
            shot=shot, datapath='/data/SPI', camera=camera)
        self.data = self.photron_data.data
        self.bg = self.data[0]
        self.cihx = self.photron_data.cihx

        # helping variables
        self.framerate = self.cihx['Record Rate(fps)']
        self.startframe = self.cihx['Start Frame']
        # 'Start Frame': int(raw_cih_dict['cih']['frameInfo']['startFrame'])
        self.im_num = np.shape(self.data)[0]
        self.t_ax = np.linspace((self.startframe)/self.framerate*1000,
                                (self.startframe+self.im_num)/self.framerate*1000, self.im_num)
        self.length_pixel = 0.308  # mm/pixel, needs to be cvaliberated

    def tube_rot(self):
        # calculates the rotation in degreees of the flight tube relative to the camera
        # bg: an image containing the flight tube, usually the first "background" frame
        degs = np.array([])
        grads = np.array([])
        for i in range(-140, 40):
            rotated = ndimage.rotate(self.bg, i/40)
            data_grad = np.gradient(np.sum(rotated[60:230, 100:150], axis=1))
            degs = np.append(degs, i/40)
            grads = np.append(grads, max(data_grad)-min(data_grad))
        grads_smooth = savgol_filter(grads, 171, 3)
        return(degs[np.argmax(grads_smooth)])

    def get_pellet_pos(self, im_i):
        # returns the x and y position of the pellet
        # x - end coordinate; y - lower coordinate
        # (1*(self.data[im_i]>#filters.threshold_local((self.data[im_i]),51)))[90:200,135:]
        data = self.data[im_i, 90:200, 135:]
        data_xgrad = np.gradient(np.sum(data[10:-10], axis=0))

        # plt.imshow(data)
        # plt.plot(data_ygrad+60,"r")
        # plt.show()

        pos_x, pos_y = float('NaN'), float('NaN')
        if max(data_xgrad[1:]) > 230000:
            pos_x = np.argmax(data_xgrad)+135
            if pos_x == 135:
                pos_x = float('NaN')
            else:
                data_ygrad = -np.gradient(np.sum(data[:50], axis=1))
                if max(data_ygrad) > 20000:
                    pos_y = np.argmax(data_ygrad)+90
                else:
                    return np.argmax(data_xgrad)+135, float('NaN')
        return pos_x, pos_y

    def get_pellet_pos_all(self):
        pellet_pos_px = []
        pellet_pos_py = []
        for i in range(self.im_num):
            x, y = self.get_pellet_pos(i)
            pellet_pos_px.append(x)
            pellet_pos_py.append(y)
        self.pellet_pos_px = np.array(pellet_pos_px)
        self.pellet_pos_py = np.array(pellet_pos_py)

        self.pellet_pos_x = self.pellet_pos_px * self.length_pixel  # mm
        self.pellet_pos_y = self.pellet_pos_py * self.length_pixel  # mm
        self.pellet_frames = np.argwhere(
            ~np.isnan(self.pellet_pos_px)).flatten()

        self.pellet_speed = np.gradient(
            self.pellet_pos_x)*self.framerate/1000  # m/s

        # plt.plot(self.pellet_pos_px-135)
        # plt.plot(self.pellet_pos_py-90)
        # plt.plot(self.pellet_speed)
        # plt.show()

    def get_turbulence(self):
        self.diff = self.data[1:]*1.0-self.data[:-1]
        self.avgdiff = np.average(abs(self.diff), axis=(1, 2))
        # plt.figure()
        # plt.plot(np.average(abs(self.diff),axis=(1,2)))
        # plt.plot(np.average((self.diff),axis=(1,2)))
        # plt.plot(np.var((self.diff)/5,axis=(1,2)))
        
        
