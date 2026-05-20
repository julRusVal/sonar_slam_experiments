cmake_minimum_required(VERSION 3.10)
project(sonar_slam_experiments)

find_package(ament_cmake REQUIRED)

install(DIRECTORY datasets launch docs
  DESTINATION share/${PROJECT_NAME}
)

install(FILES resource/dataset_loader.py
  DESTINATION share/${PROJECT_NAME}/python
)

ament_package()
