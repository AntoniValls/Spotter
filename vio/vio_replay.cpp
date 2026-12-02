// Offline replay of a SmartGaze recording through Sqrt-VINS (ov_srvins::BgVio).
//
//   vio_replay <recording_dir> <estimator_config.yaml> <out_poses.csv>
//
// Recording layout (same as SmartGaze3's StoredImages / StoredImu):
//   frames.txt  "<t_us>,<image name>"        t_us = microseconds since the recording started
//   img/<name>  colour frames
//   imu.txt     header, then "<t_us>,gx,gy,gz,ax,ay,az,mx,my,mz,temp"   gyro rad/s, accel in g
//
// Feeding follows SmartGaze3's LocalizationLayer: the accelerometer is scaled g -> m/s^2, frames are
// converted to grayscale, both streams use the recording clock in seconds. The estimator drops camera
// frames when its queue is full, so the replay waits for it instead of running at wall-clock speed.
//
// Output CSV: t_s, px, py, pz, qx, qy, qz, qw, valid, in_drift   (position of the IMU in the VIO global
// frame, metres; quaternion of the IMU-to-global rotation, Hamilton convention, x y z w).
// Not replicated from the app: the automatic silent re-initialisation (a restart would start a new VIO frame).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/BgVio.h"

struct ImuSample { double t; Eigen::Vector3d gyro, acc; };
struct FrameRef { double t; std::string name; };

static std::vector<ImuSample> load_imu(const std::string &path) {
  std::ifstream f(path);
  if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(1); }
  std::vector<ImuSample> v;
  std::string line;
  std::getline(f, line);  // header
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream is(line);
    double us, g[3], a[3];
    if (!(is >> us >> g[0] >> g[1] >> g[2] >> a[0] >> a[1] >> a[2])) continue;
    constexpr double k_accel_scale = 9.80665;  // accelerometer arrives in g
    v.push_back({us * 1e-6, {g[0], g[1], g[2]}, {a[0] * k_accel_scale, a[1] * k_accel_scale, a[2] * k_accel_scale}});
  }
  std::sort(v.begin(), v.end(), [](const ImuSample &a, const ImuSample &b) { return a.t < b.t; });
  return v;
}

static std::vector<FrameRef> load_frames(const std::string &path) {
  std::ifstream f(path);
  if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(1); }
  std::vector<FrameRef> v;
  std::string line;
  while (std::getline(f, line)) {
    auto c = line.find(',');
    if (c == std::string::npos) continue;
    std::string name = line.substr(c + 1);
    while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
    v.push_back({std::stod(line.substr(0, c)) * 1e-6, name});
  }
  std::sort(v.begin(), v.end(), [](const FrameRef &a, const FrameRef &b) { return a.t < b.t; });
  return v;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0] << " <recording_dir> <estimator_config.yaml> <out_poses.csv>\n";
    return 2;
  }
  const std::string dir = argv[1];
  const auto imu = load_imu(dir + "/imu.txt");
  const auto frames = load_frames(dir + "/frames.txt");
  std::cout << "IMU samples: " << imu.size() << "   frames: " << frames.size() << std::endl;

  ov_srvins::BgVioOptions opts;  // defaults; SmartGaze3's app.yaml may override these (init gates, drift limits)
  ov_srvins::BgVio vio(argv[2], opts);

  std::ofstream out(argv[3]);
  out << "t_s,px,py,pz,qx,qy,qz,qw,valid,in_drift\n";
  out.precision(9);

  size_t next_imu = 0, written = 0, valid_n = 0;
  double last_written_t = -1.0;
  const auto t_start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < frames.size(); ++i) {
    const FrameRef &fr = frames[i];
    // the estimator only processes a frame once an IMU sample past its timestamp has arrived
    while (next_imu < imu.size() && imu[next_imu].t <= fr.t) {
      vio.feed_imu(imu[next_imu].t, imu[next_imu].gyro, imu[next_imu].acc);
      ++next_imu;
    }
    if (next_imu < imu.size()) {
      vio.feed_imu(imu[next_imu].t, imu[next_imu].gyro, imu[next_imu].acc);
      ++next_imu;
    }
    cv::Mat bgr = cv::imread(dir + "/img/" + fr.name, cv::IMREAD_COLOR);
    if (bgr.empty()) { std::cerr << "cannot read " << fr.name << "\n"; continue; }
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    // wait for room in the estimator's camera queue (cap 3) so that no frame is dropped
    while (vio.stats().camera_queue_depth >= 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    vio.feed_camera(fr.t, {gray}, {0});

    // each processed frame publishes a pose stamped with its own time; record every new one
    const auto p = vio.current_pose();
    if (p.valid && p.timestamp_s > last_written_t) {
      const Eigen::Quaterniond q(p.R_GtoI.transpose());  // IMU -> global
      out << p.timestamp_s << ',' << p.p_IinG.x() << ',' << p.p_IinG.y() << ',' << p.p_IinG.z() << ','
          << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ",1,"
          << (vio.current_status().in_drift ? 1 : 0) << '\n';
      last_written_t = p.timestamp_s;
      ++written;
    }
    if (p.valid) ++valid_n;
    if (i % 200 == 0) {
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      std::cout << "frame " << i << "/" << frames.size() << "  recording t=" << fr.t << " s  init=" << vio.initialized()
                << "  dropped=" << vio.stats().frames_dropped << "  wall " << wall << " s" << std::endl;
    }
  }
  // the destructor drains the queue; poses of the last frames are not captured here (a few frames at the end)
  std::cout << "poses written: " << written << " (valid at " << valid_n << " of " << frames.size()
            << " frames)   dropped frames: " << vio.stats().frames_dropped << std::endl;
  return 0;
}
