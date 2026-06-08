# Bag topic reference

Auto-generated from rosbag2 `metadata.yaml` files under `$SONAR_SLAM_DATA_ROOT`.

> **Recommended bag for GTSAM + DUFOMap integration testing: `beckholmen_surface`.**
> It is the only bag that carries *all* sensor modalities the factor graph needs
> (IMU, GPS, DVL, altimeter/depth, sonar point cloud) and already has a
> `hydrobatic_localization` config + launch + conversion nodes.
> See [rationale](#which-bag-to-test-with) at the bottom.

---

## beckholmen_surface

| Field | Value |
|-------|-------|
| Bag dir | `beckholmen_surface_with_target_images_fixed` |
| Platform | Surface vessel |
| Duration | 919 s (15.3 min) |
| Total messages | 333 285 |
| Modalities | IMU, GPS, DVL, altimeter, sonar point cloud, side-scan |

### Topics (non-zero message count)

| Topic | Type | Count | ~Hz |
|-------|------|------:|----:|
| `/imu/velocity` | `geometry_msgs/msg/TwistStamped` | 31 343 | 34.1 |
| `/nucleus_node/imu_packets` | `interfaces/msg/IMU` | 23 197 | 25.2 |
| `/isss_stick/isss/raw` | `smarc_msgs/msg/ISSS` | 20 920 | 22.8 |
| `/imu/mag` | `sensor_msgs/msg/MagneticField` | 16 421 | 17.9 |
| `/sbg/utc_time` | `sbg_driver/msg/SbgUtcTime` | 16 351 | 17.8 |
| `/sbg/mag` | `sbg_driver/msg/SbgMag` | 16 347 | 17.8 |
| `/sbg/ekf_quat` | `sbg_driver/msg/SbgEkfQuat` | 16 343 | 17.8 |
| `/sbg/status` | `sbg_driver/msg/SbgStatus` | 16 335 | 17.8 |
| `/imu/data` | `sensor_msgs/msg/Imu` | 16 325 | 17.8 |
| `/imu/utc_ref` | `sensor_msgs/msg/TimeReference` | 16 276 | 17.7 |
| `/sbg/imu_data` | `sbg_driver/msg/SbgImuData` | 16 274 | 17.7 |
| `/imu/temp` | `sensor_msgs/msg/Temperature` | 16 241 | 17.7 |
| `/sbg/ekf_nav` | `sbg_driver/msg/SbgEkfNav` | 16 139 | 17.6 |
| `/imu/pos_ecef` | `geometry_msgs/msg/PointStamped` | 16 107 | 17.5 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 16 065 | 17.5 |
| `/imu/odometry` | `nav_msgs/msg/Odometry` | 15 865 | 17.3 |
| `/isss/waterfall2` | `sensor_msgs/msg/Image` | 11 472 | 12.5 |
| `/sonar/depth_image` | `sensor_msgs/msg/Image` | 4 572 | 5.0 |
| `/sonar/intensity_image` | `sensor_msgs/msg/Image` | 4 554 | 5.0 |
| `/imu/nav_sat_fix` | `sensor_msgs/msg/NavSatFix` | 3 992 | 4.3 |
| `/sbg/gps_pos` | `sbg_driver/msg/SbgGpsPos` | 3 566 | 3.9 |
| `/sbg/gps_hdt` | `sbg_driver/msg/SbgGpsHdt` | 3 544 | 3.9 |
| `/sbg/gps_vel` | `sbg_driver/msg/SbgGpsVel` | 3 476 | 3.8 |
| `/sonar/point_cloud` | `sensor_msgs/msg/PointCloud2` | 3 411 | 3.7 |
| `/nucleus_node/ahrs_packets` | `interfaces/msg/AHRS` | 2 756 | 3.0 |
| `/rtcm` | `rtcm_msgs/msg/Message` | 2 491 | 2.7 |
| `/nmea` | `nmea_msgs/msg/Sentence` | 828 | 0.9 |
| `/sbg/gps_raw` | `sbg_driver/msg/SbgGpsRaw` | 821 | 0.9 |
| `/nucleus_node/altimeter_packets` | `interfaces/msg/Altimeter` | 452 | 0.5 |
| `/nucleus_node/bottom_track_packets` | `interfaces/msg/BottomTrack` | 391 | 0.4 |
| `/nucleus_node/water_track_packets` | `interfaces/msg/WaterTrack` | 363 | 0.4 |
| `/rosout` | `rcl_interfaces/msg/Log` | 45 | 0.0 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 2 | 0.0 |

### TF frame tree

```
map
└── odom  [static]
    └── base_link
        ├── 3d_link       [static]  (sonar)
        ├── acomm_link    [static]  (acoustic modem)
        ├── dvl_link      [static]  (Nucleus DVL)
        └── isss_link     [static]  (ISSS side-scan)
```

The SBG driver publishes `odom -> base_link` at ~17.5 Hz. All sensor frames are static offsets from `base_link`. The `map -> odom` static transform is broadcast once at startup.

### Mapping to estimator inputs

| Estimator input | Bag topic | Conversion needed |
|-----------------|-----------|-------------------|
| IMU (`sensor_msgs/Imu`) | `/imu/data` | Direct (remap) |
| GPS (`sensor_msgs/NavSatFix`) | `/imu/nav_sat_fix` | Direct (remap) — or via `gps_to_utm.py` |
| DVL (`smarc_msgs/DVL`) | `/nucleus_node/bottom_track_packets` | `nucleus_to_dvl.py` (`interfaces/BottomTrack` -> `smarc_msgs/DVL`) |
| Depth (`sensor_msgs/FluidPressure`) | `/nucleus_node/altimeter_packets` | `altimeter_to_pressure.py` (`interfaces/Altimeter` -> `FluidPressure`) |
| Sonar cloud (`sensor_msgs/PointCloud2`) | `/sonar/point_cloud` | Direct |
| Odometry reference | `/imu/odometry` | SBG EKF fused — usable as ground-truth comparison |

---

## best_brov

| Field | Value |
|-------|-------|
| Bag dir | `best_brov_rosbag2_2025_12_14-09_56_06` |
| Platform | ROV (BlueROV2 Heavy) |
| Duration | 466 s (7.8 min) |
| Total messages | 153 906 |
| Modalities | IMU, GPS, DVL, sonar point cloud |

### Topics (non-zero, excluding Mavlink raw and system topics)

| Topic | Type | Count | ~Hz |
|-------|------|------:|----:|
| `/mavros/imu/data` | `sensor_msgs/msg/Imu` | 7 366 | 15.8 |
| `/sonar/depth_image` | `sensor_msgs/msg/Image` | 2 796 | 6.0 |
| `/sonar/intensity_image` | `sensor_msgs/msg/Image` | 2 796 | 6.0 |
| `/sonar/point_cloud` | `sensor_msgs/msg/PointCloud2` | 2 796 | 6.0 |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | 2 327 | 5.0 |
| `/saabmarine/core/dvl` | `smarc_msgs/msg/DVL` | 2 292 | 4.9 |
| `/saabmarine/dr/odom` | `nav_msgs/msg/Odometry` | 1 375 | 3.0 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 1 375 | 3.0 |
| `/mavros/global_position/compass_hdg` | `std_msgs/msg/Float64` | 1 372 | 2.9 |
| `/mavros/battery` | `sensor_msgs/msg/BatteryState` | 1 372 | 2.9 |
| `/mavros/local_position/pose` | `geometry_msgs/msg/PoseStamped` | 1 372 | 2.9 |
| `/mavros/local_position/velocity_local` | `geometry_msgs/msg/TwistStamped` | 1 372 | 2.9 |
| `/mavros/local_position/velocity_body` | `geometry_msgs/msg/TwistStamped` | 1 372 | 2.9 |
| `/mavros/local_position/odom` | `nav_msgs/msg/Odometry` | 1 372 | 2.9 |
| `/mavros/global_position/local` | `nav_msgs/msg/Odometry` | 1 372 | 2.9 |
| `/mavros/global_position/global` | `sensor_msgs/msg/NavSatFix` | 1 372 | 2.9 |
| `/mavros/global_position/rel_alt` | `std_msgs/msg/Float64` | 1 372 | 2.9 |
| `/mavros/imu/mag` | `sensor_msgs/msg/MagneticField` | 913 | 2.0 |
| `/mavros/imu/data_raw` | `sensor_msgs/msg/Imu` | 913 | 2.0 |
| `/mavros/global_position/raw/fix` | `sensor_msgs/msg/NavSatFix` | 912 | 2.0 |
| `/mavros/global_position/raw/gps_vel` | `geometry_msgs/msg/TwistStamped` | 912 | 2.0 |
| `/mavros/imu/diff_pressure` | `sensor_msgs/msg/FluidPressure` | 912 | 2.0 |
| `/mavros/imu/static_pressure` | `sensor_msgs/msg/FluidPressure` | 912 | 2.0 |
| `/mavros/imu/temperature_baro` | `sensor_msgs/msg/Temperature` | 912 | 2.0 |
| `/navpvt` | `ublox_msgs/msg/NavPVT` | 466 | 1.0 |
| `/fix` | `sensor_msgs/msg/NavSatFix` | 466 | 1.0 |
| `/fix_velocity` | `geometry_msgs/msg/TwistWithCovarianceStamped` | 466 | 1.0 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 3 | 0.0 |

### TF frame tree

```
base_link
└── base_link_frd  [static]  (FRD body frame for Mavros/PX4)

map
├── map_ned        [static]  (NED companion frame)
└── saabmarine/odom  [static]
    └── saabmarine/base_link          (~3.0 Hz, from Saabmarine DR)
        ├── saabmarine/dvl_frame  [static]
        └── saabmarine/sonar_link [static]

odom
└── odom_ned       [static]
```

The Saabmarine dead-reckoning driver publishes `saabmarine/odom -> saabmarine/base_link` at ~3 Hz. Mavros publishes `base_link` / `base_link_frd` for its own EKF. The sonar is attached to the Saabmarine frame tree. Note the two disconnected frame trees (`base_link` from Mavros and `saabmarine/base_link` from DR).

### Mapping to estimator inputs

| Estimator input | Bag topic | Conversion needed |
|-----------------|-----------|-------------------|
| IMU | `/mavros/imu/data` | Remap only |
| GPS | `/mavros/global_position/raw/fix` | Remap only |
| DVL | `/saabmarine/core/dvl` | **Already `smarc_msgs/DVL`** — direct remap |
| Depth | `/mavros/imu/static_pressure` | **Already `sensor_msgs/FluidPressure`** — direct remap |
| Sonar cloud | `/sonar/point_cloud` | Direct |
| Odometry reference | `/saabmarine/dr/odom` | Fused dead-reckoning — comparison only |

---

## diving_01

| Field | Value |
|-------|-------|
| Bag dir | `diving_01` |
| Platform | ROV (water tank, MoCap environment) |
| Duration | 216 s (3.6 min) |
| Total messages | 179 780 |
| Modalities | Sonar point cloud, MoCap ground truth |

### Topics (non-zero, excluding URDF descriptions)

| Topic | Type | Count | ~Hz |
|-------|------|------:|----:|
| `/tf` | `tf2_msgs/msg/TFMessage` | 41 201 | 190.4 |
| `/mocap/saabmarine/pose` | `geometry_msgs/msg/PoseStamped` | 20 958 | 96.8 |
| `/mocap/saabmarine/odom` | `nav_msgs/msg/Odometry` | 20 865 | 96.4 |
| `/mocap/saabmarine/velocity` | `geometry_msgs/msg/TwistStamped` | 20 864 | 96.4 |
| `/mocap/hula/pose` | `geometry_msgs/msg/PoseStamped` | 20 352 | 94.0 |
| `/mocap/hula/velocity` | `geometry_msgs/msg/TwistStamped` | 20 337 | 94.0 |
| `/mocap/hula/odom` | `nav_msgs/msg/Odometry` | 20 334 | 94.0 |
| `/mocap/tank/gps` | `sensor_msgs/msg/NavSatFix` | 10 771 | 49.8 |
| `/sonar/intensity_image` | `sensor_msgs/msg/Image` | 1 298 | 6.0 |
| `/sonar/point_cloud` | `sensor_msgs/msg/PointCloud2` | 1 298 | 6.0 |
| `/sonar/depth_image` | `sensor_msgs/msg/Image` | 1 298 | 6.0 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 12 | 0.1 |

### TF frame tree

```
utm_34_V
└── tank_local  [static]
    └── tank_base  [static]
        └── mocap  [static]
            ├── mocap_enu            [static]
            ├── hula/base_link       (~94 Hz, MoCap tracked)
            ├── saabmarine/base_link (~96 Hz, MoCap tracked)
            │   ├── saabmarine/dvl_frame   [static]
            │   └── saabmarine/sonar_link  [static]
            └── sonar                [static]

sam/base_link  (disconnected — URDF-only, no dynamic TF)
├── sam/dvl_link       [static]
├── sam/gps_link       [static]
├── sam/imu_link       [static]
├── sam/pressure_link  [static]
├── sam/camera_*       [static]  (multiple)
├── sam/front_prop_link [static]
├── sam/back_prop_link  [static]
└── sam/thruster_yaw_link [static]
    └── sam/thruster_link  [static]

landing_pad_optitrack
└── floatsam/base_link [static]
```

MoCap drives `saabmarine/base_link` (the ROV carrying the sonar) at ~96 Hz, rooted in `utm_34_V` via a static chain. The `sam/base_link` tree is from loaded URDFs and has no dynamic publisher in this bag. The sonar point cloud is in `saabmarine/sonar_link`.

### Notes

- **No IMU, DVL, or barometer topics.** Pose comes entirely from MoCap via TF.
- Useful for DUFOMap-only testing (ground-truth pose available), not for state estimation.

---

## evolo_sample_run

| Field | Value |
|-------|-------|
| Bag dir | `evolo_sample_run` |
| Platform | Surface USV (Evolo) |
| Duration | 743 s (12.4 min) |
| Total messages | 655 183 |
| Modalities | LiDAR, IMU, GPS, camera, sidescan |

### Topics (non-zero, selected — full bag has 50 topics)

| Topic | Type | Count | ~Hz |
|-------|------|------:|----:|
| `/evolo/sensors/lidar/imu` | `sensor_msgs/msg/Imu` | 74 289 | 100.0 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 56 951 | 76.7 |
| `/evolo/sbg/ekf_nav` | `sbg_driver/msg/SbgEkfNav` | 37 148 | 50.0 |
| `/evolo/sbg/ekf_quat` | `sbg_driver/msg/SbgEkfQuat` | 37 147 | 50.0 |
| `/evolo/sbg/imu_data` | `sbg_driver/msg/SbgImuData` | 37 145 | 50.0 |
| `/evolo/sensors/gimbal_camera/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 22 288 | 30.0 |
| `/footprint_odom` | `nav_msgs/msg/Odometry` | 18 575 | 25.0 |
| `/filtered/pc/pointcloud` | `sensor_msgs/msg/PointCloud2` | 7 430 | 10.0 |
| `/evolo/sensors/lidar/points` | `sensor_msgs/msg/PointCloud2` | 7 428 | 10.0 |
| `/evolo/smarc/odom` | `nav_msgs/msg/Odometry` | 7 429 | 10.0 |
| `/payload/sidescan` | `smarc_msgs/msg/Sidescan` | 5 552 | 7.5 |
| `/evolo/sbg/gps_pos` | `sbg_driver/msg/SbgGpsPos` | 3 732 | 5.0 |
| `/evolo/sbg/gps_vel` | `sbg_driver/msg/SbgGpsVel` | 3 714 | 5.0 |
| `/evolo/sbg/gps_hdt` | `sbg_driver/msg/SbgGpsHdt` | 3 701 | 5.0 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 746 | 1.0 |

### TF frame tree

```
utm_31_U
└── utm  [static]
    └── evolo/odom  [static]
        ├── base_footprint         (~25 Hz, footprint_odom)
        └── evolo/base_link        (~10 Hz, evolo/smarc/odom)
            ├── evolo/lidar_link   [static]
            │   └── os_sensor      [static]
            │       ├── os_imu     [static]
            │       └── os_lidar   [static]
            └── evolo/gimbal/z1_base  [static]
                └── evolo/gimbal/z1_yaw_link     (dynamic, gimbal joint)
                    └── evolo/gimbal/z1_roll_link  (dynamic, gimbal joint)
                        └── evolo/gimbal/z1_pitch_link  (dynamic, gimbal joint)
                            └── evolo/gimbal/z1_camera_link  [static]
                                └── evolo/gimbal/z1_optical_frame  [static]
```

The Evolo navigation publishes two odom sources: `base_footprint` at ~25 Hz and `evolo/base_link` at ~10 Hz. Lidar is attached as `os_sensor` under `evolo/lidar_link`. The gimbal chain has dynamic joint-state transforms. Rooted in `utm_31_U`.

> **Note:** The db3 file has partial corruption; 9 of the 746 `/tf_static` messages were recovered. Some additional static sensor frames may be present but unreadable.

### Notes

- **LiDAR, not sonar.** Uses Ouster lidar at 10 Hz, not the Waterlinked 3D sonar.
- No DVL or altimeter.
- No `sensor_msgs/NavSatFix` — GPS is only available as `sbg_driver/SbgGpsPos`.
- Multi-publisher `/tf_static` — requires `--ros-args -p tf_static_keep_all:=true`.
- Good for DUFOMap surface testing, not suitable for the sonar SLAM factor graph.

---

## Which bag to test with

For the GTSAM + DUFOMap integration (Phases 0–4 of the architecture rollout), **`beckholmen_surface`** is the clear choice:

| Criterion | beckholmen | best_brov | diving_01 | evolo |
|-----------|:----------:|:---------:|:---------:|:-----:|
| IMU (`sensor_msgs/Imu`) | 17.8 Hz | 15.8 Hz | -- | 100 Hz (lidar IMU) |
| GPS (`sensor_msgs/NavSatFix`) | 4.3 Hz | 2.0 Hz | -- | -- (SBG-only) |
| DVL (raw or `smarc_msgs/DVL`) | 0.4 Hz | 4.9 Hz | -- | -- |
| Depth / pressure | 0.5 Hz (altimeter) | 2.0 Hz (baro) | -- | -- |
| Sonar point cloud | 3.7 Hz | 6.0 Hz | 6.0 Hz | -- (lidar) |
| Existing GTSAM config + launch | **yes** | no | no | no |
| Existing conversion nodes | **yes** | not needed | n/a | n/a |
| Has been used with DUFOMap | **yes** | yes | yes | yes |
| Has odometry ground-truth ref | **yes** (SBG EKF) | partial (DR) | **yes** (MoCap) | yes (SBG EKF) |
| Duration | 15 min | 8 min | 3.6 min | 12 min |

**Why Beckholmen wins:**

1. **Full sensor complement.** Only bag (besides best_brov) that has IMU + GPS + DVL + depth + sonar cloud — everything the GTSAM graph consumes.
2. **Ready to go.** `config/beckholmen.yaml`, `localize_beckholmen_bag.launch`, `nucleus_to_dvl.py`, and `altimeter_to_pressure.py` already exist and were validated to build.
3. **Longest run with sonar.** 15 min / 3 411 sonar scans gives the most data for drift analysis and submap testing.
4. **SBG EKF odometry** on `/imu/odometry` provides a fused reference trajectory for ATE comparison.

**best_brov** is the natural second candidate — it has native `smarc_msgs/DVL` (no conversion needed) and `FluidPressure`, but still needs a hydrobatic config and launch with BROV-specific topic remaps. Good for cross-platform validation after Beckholmen works.

**diving_01** has MoCap ground truth but no IMU/DVL/GPS — only useful for DUFOMap-only or scan-matching-only experiments with known pose.

**evolo_sample_run** uses lidar, not sonar, and lacks DVL/depth — not relevant for the sonar SLAM pipeline.
