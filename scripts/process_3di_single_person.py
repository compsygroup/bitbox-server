import numpy as np
import argparse
import warnings
from time import time
import os


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
   
def process_single_video(args, morphable_model='BFMmm-19830'):
    vid_fpath0 = args.video_path
    landmark_fpath = args.landmark_path
    landmark_model = args.landmark_model
    out_dir_base = args.out_dir
    camera_param = args.camera_param
    do_undistort = args.undistort
    cfgid = args.cfgid
    write_2D_landmarks = args.write_2D_landmarks
    write_canonical3D_landmarks = args.write_canonical3D_landmarks
    smooth_pose_exp = args.smooth_pose_exp
    
    if write_canonical3D_landmarks:
        smooth_pose_exp = True   
    
    out_dir_pre = out_dir_base + '/' 
    os.makedirs(out_dir_pre, exist_ok=True)
    
    Nsteps = 2
        
    if smooth_pose_exp:
        Nsteps += 1
        
    if write_canonical3D_landmarks:
        Nsteps += 1
    
    curstep = 0

    if do_undistort:
        bbn0 = '.'.join(os.path.basename(vid_fpath0).split('.')[:-1])
        vid_fpath = '%s/%s_undistorted.mp4' % (out_dir_pre, bbn0)
        cmd = './video_undistort %s %s %s' % (vid_fpath0, camera_param, vid_fpath)
        
        # Command #0: Undistort video (if necessary)
        if not os.path.exists(vid_fpath):
            print('Preprocessing: Undistorting video')
            print(cmd)
            os.system(cmd)
    else:
        vid_fpath = vid_fpath0
    
    bbn = '.'.join(os.path.basename(vid_fpath).split('.')[:-1])
    vid_bn = os.path.basename(vid_fpath).split('.')[0]
    
    cfg_landmark = './configs/%s.cfg%d.%s.txt' % (morphable_model, cfgid, landmark_model)
    cfg_fpath = './configs/%s.cfg%d.%s.txt' % (morphable_model, cfgid, landmark_model)
    cfg_bn = '.'.join(os.path.basename(cfg_fpath).split('.')[:-1])
    
    if not os.path.exists(out_dir_base):
        os.mkdir(out_dir_base)
    
    if not os.path.exists(out_dir_pre):
        os.mkdir(out_dir_pre)
    
    out_dir = '%s/%s' % (out_dir_base, cfg_bn)
    
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)
    
    #rects_fpath = '%s/%s.face_rects' % (out_dir_pre, vid_bn)
    landmarks_fpath = landmark_fpath#'%s/%s.landmarks.%s' % (out_dir_pre, vid_bn, landmark_model)
            
    shp_cfpath = '%s/%s.alphas' % (out_dir, vid_bn)
    tex_cfpath = '%s/%s.betas' % (out_dir, vid_bn)
    shp_fpath = '%s/%s.shp' % (out_dir, vid_bn)
    tex_fpath = '%s/%s.tex' % (out_dir, vid_bn)
    shpsm_fpath = '%s/%s.shp_sm' % (out_dir, vid_bn)
    texsm_fpath = '%s/%s.tex_sm' % (out_dir, vid_bn)
    
    # curstep += 1
    # cmd_rects = './video_detect_face %s %s' % (vid_fpath, rects_fpath)
    
    # print('Step %d: Face detection on all frames' % (curstep))
    # print('======================================')
    # # Command #1: Detect face rectangles
    # print(cmd_rects)
    # t0 = time()
    # os.system(cmd_rects)
    # print('\t > Took %.2f secs' % (time()-t0))
    
    # curstep += 1
    # cmd_landmarks = './video_detect_landmarks %s %s %s %s' % (vid_fpath, rects_fpath, landmarks_fpath, cfg_landmark)
    
    # print('\n\nStep %d: Landmark detection on all frames' % (curstep))
    # print('===========================================')
    # # Command #2: Detect landmarks per face rectangle
    # print(cmd_landmarks)
    # t0 = time()
    # os.system(cmd_landmarks)
    # print('\t > Took %.2f secs' % (time()-t0))
    
    curstep += 1
    cmd_identity = './video_learn_identity %s %s %s %s %s %s' % (vid_fpath, landmarks_fpath, cfg_landmark, 
                                                                            camera_param, shp_cfpath, tex_cfpath)
    print('\n\nStep %d: Learning subject identity' % (curstep))
    print('===================================')
    # Command #3: Learn identity
    
    print(cmd_identity)
    t0 = time()
    os.system(cmd_identity)
    print('\t > Took %.2f secs' % (time()-t0))
    
    cmd_save = 'python ./scripts/save_identity_and_shape.py %s %s %s %s %s %s %s' % (shp_cfpath, tex_cfpath, '1', '0.4', shp_fpath, tex_fpath, morphable_model)
    os.system(cmd_save)
        
    cmd_save = 'python ./scripts/save_identity_and_shape.py %s %s %s %s %s %s %s' % (shp_cfpath, tex_cfpath, '0.7', '0.7', shpsm_fpath, texsm_fpath, morphable_model)
    os.system(cmd_save)
    
    exp_path = '%s/%s.expressions' % (out_dir, bbn)
    exps_path = '%s/%s.expressions_smooth' % (out_dir, bbn)
    pose_path = '%s/%s.poses'  % (out_dir, bbn)
    poses_path = '%s/%s.poses_smooth'  % (out_dir, bbn)
    illum_path = '%s/%s.illums' % (out_dir, bbn)
        
    lmks_path = '%s/%s.2Dlmks' % (out_dir, bbn)
    canonical_lmks_path = '%s/%s.canonical_lmks' % (out_dir, bbn)
    
    curstep += 1
    cmd_video = './video_from_saved_identity %s %s %s %s %s %s %s %s %s' % (vid_fpath, landmarks_fpath, cfg_fpath, camera_param,
                                                                            shp_fpath, tex_fpath, exp_path, pose_path, illum_path)
    print('\n\nStep %d: Performing 3D reconstruction on the entire video' % (curstep))
    print('==========================================================')
    # Command #4: Compute pose and expression coefficients
    print(cmd_video)
    t0 = time()
    os.system(cmd_video)
    print('\t > Took %.2f secs' % (time()-t0))

    t0 = time()
    curstep += 1
    if smooth_pose_exp:
        cmd_smooth = 'python ./scripts/total_variance_rec.py %s %s %s' % (exp_path, exps_path, morphable_model)
        print('\n\nStep %d: Smoothing expression and pose coefficients over time' % (curstep))
        print('=========================================================================================')
        print(cmd_smooth)
        os.system(cmd_smooth)

        
    if smooth_pose_exp:
        cmd_smooth = 'python ./scripts/total_variance_rec_pose.py %s %s %s' % (pose_path, poses_path, morphable_model)
        print(cmd_smooth)
        os.system(cmd_smooth)
        print('\t > Took %.2f secs' % (time()-t0))

    
    
    t0 = time()
    curstep += 1
    if write_2D_landmarks:
        print('\n\nStep %d: Producing landmarks video' % (curstep))
        print('===================================')
        cmd_lmks = './write_2Dlandmarks_3DI %s %s %s %s %s %s %s' % (vid_fpath, cfg_fpath, camera_param, shp_fpath, 
                                                                    exps_path, poses_path, lmks_path)
        print(cmd_lmks)
        os.system(cmd_lmks)
        
    curstep += 1
    if write_canonical3D_landmarks:
        
        cmd_canonical_lmks = 'python ./scripts/produce_canonicalized_3Dlandmarks.py %s %s %s' % (exps_path, 
                                                                                            canonical_lmks_path,
                                                                                            morphable_model)
        print('\n\nStep %d: Producing canonicalized landmarks' % (curstep))
        print('===================================')

        os.system(cmd_canonical_lmks)
          
                    
    return (pose_path, exp_path, illum_path)




if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
                        prog='process_video',
                        description='Perform 3D reconstruction via 3DI',
                        epilog="""The default parameters are tuned to produce little jitter but they lead to slow processing.
                        You can speed up by (1) setting cfgid to 2 and (2) turning off smoothing (set smooth_pose_exp to False.)
                        """)

    parser.add_argument('out_dir', type=str,
                        help="""Directory that will contain all the processing output. Will be 
                        created if it doesn't exist.""")
    parser.add_argument('video_path', type=str, 
                        help="""Path of the video file to be processed.""")
    parser.add_argument('landmark_path', type=str, 
                        help="""Path of the landmarks file to be used.""")
    parser.add_argument('--camera_param', type=str, default='30', required=False, 
                        help="""Camera parameter, which is either a float or a string.
                        If it is a float, it is the field of view (in degrees) of the camera model
                        to be used during reconstruction. If it is a string, it is
                        the path to the (yaml) file that contains OpenCV camera calibration.""")
    parser.add_argument('--landmark_model', default='global4', type=str,
                        help="""The landmark model to be used. Default value is 'global4', 
                        different landmark models may be supported in the future.""")
    parser.add_argument('--cfgid', default=1, type=int, 
                        help="""The id of configuration file to be used by 3DI. Set to 1 for 
                        the default config file and 2 for a configuration file that's faster 
                        but produces more jittery output.""")
    parser.add_argument('--undistort', default=False, type=str2bool,
                        help="""This will determine whether the video will be undistorted prior
                        to 3D reconstruction. This parameter should be False unless you (1) provide 
                        a string as a camera_param (i.e., a calibration parameter) and (2) the calibration 
                        data contains undistortion parameters.""")
    parser.add_argument('--smooth_pose_exp', default=True, type=str2bool, 
                        help="""Smooth the pose and expression coefficients. Processing speed: ~10fps (very approximately). """)
    parser.add_argument('--write_2D_landmarks', default=False, type=str2bool,
                        help="""Write 2D landmarks produced by 3DI. Requires the smooth_pose_exp parameter to be True.""")
    parser.add_argument('--write_canonical3D_landmarks', default=True, type=str2bool,
                        help="""Write canonicalized 3D landmarks produced by 3DI. Requires the smooth_pose_exp parameter to be True.""")
    
    args = parser.parse_args()
    
    process_single_video(args)
