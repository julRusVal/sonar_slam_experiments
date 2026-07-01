cmake_minimum_required(VERSION 3.10)
project(sonar_slam_experiments)

find_package(ament_cmake REQUIRED)

install(DIRECTORY datasets launch docs configs rviz
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/extraction/extract_bag_images.py
                  scripts/filtering/angular_range_median_node.py
                  scripts/analysis/compute_gt_sensor_coverage.py
                  scripts/analysis/compute_sensor_distortion.py
                  scripts/analysis/view_distortion_comparison.py
                  scripts/filtering/angular_range_correction_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES resource/dataset_loader.py
              resource/angular_range_median.py
              resource/range_image.py
  DESTINATION share/${PROJECT_NAME}/python
)

ament_package()
