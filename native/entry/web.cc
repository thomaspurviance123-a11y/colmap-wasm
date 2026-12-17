// Browser entry (src/worker.ts): a C API over COLMAP's CPU SIFT extraction and
// the geometric verification + view-graph calibration + global mapper
// pipeline, on an in-memory database. Matching happens outside (WebGPU,
// src/sift-matcher.ts). Single-threaded; results stay valid until the next
// call of the same group.
#include "colmap/controllers/global_pipeline.h"
#include "colmap/estimators/global_positioning.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/estimators/view_graph_calibration.h"
#include "colmap/feature/extractor.h"
#include "colmap/feature/sift.h"
#include "colmap/math/random.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction_manager.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <emscripten/emscripten.h>

#include <cstdio>
#include <unordered_map>

using namespace colmap;

namespace {

std::string g_error;

template <typename F>
int Guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    g_error = e.what();
    std::fprintf(stderr, "error: %s\n", e.what());
    return -1;
  }
}

void InitLogging() {
  static bool done = false;
  if (done) return;
  google::InitGoogleLogging("colmap");
  FLAGS_logtostderr = true;
  done = true;
}

// --- extraction
std::unique_ptr<FeatureExtractor> g_extractor;
std::vector<float> g_keypoints;  // n × 6: x, y, a11, a12, a21, a22
FeatureDescriptors g_descriptors;

// --- mapping
std::shared_ptr<Database> g_db;
Camera g_camera;
rig_t g_rig_id = kInvalidRigId;
std::vector<image_t> g_image_ids;  // by input index
std::vector<double> g_poses;       // by input index: registered, R (row-major), t
std::vector<double> g_points;      // x, y, z, error
std::vector<int32_t> g_tracks;     // per point: length, then (input index, keypoint) pairs
int g_camera_model_id = 0;
std::vector<double> g_camera_params;  // the camera model's params, COLMAP order


Camera InitialCamera(int width, int height, int model) {
  static const char* kModels[] = {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"};
  THROW_CHECK(model >= 0 && model < 4) << "unknown camera model " << model;
  return Camera::CreateFromModelName(kInvalidCameraId, kModels[model], 1.2 * std::max(width, height), width, height);
}

// Two-view geometries travel between workers as a flat list of doubles plus
// the inlier matches (uint32 pairs). Per pair: a, b, config, tri_angle, mask
// (1 E, 2 F, 4 H, 8 pose, 16 camera1, 32 camera2), the present parts in that
// order (3x3 matrices row-major, pose as qw qx qy qz tx ty tz, cameras as
// model id, width, height, prior focal, n, params), then the inlier count.
void PutMatrix(std::vector<double>& d, const Eigen::Matrix3d& m) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) d.push_back(m(r, c));
}
void PutCamera(std::vector<double>& d, const Camera& cam) {
  d.insert(d.end(), {static_cast<double>(static_cast<int>(cam.model_id)), static_cast<double>(cam.width),
                     static_cast<double>(cam.height), cam.has_prior_focal_length ? 1.0 : 0.0,
                     static_cast<double>(cam.params.size())});
  d.insert(d.end(), cam.params.begin(), cam.params.end());
}
void PutGeometry(std::vector<double>& d, std::vector<uint32_t>& u, int a, int b, const TwoViewGeometry& g) {
  const int mask = (g.E ? 1 : 0) | (g.F ? 2 : 0) | (g.H ? 4 : 0) | (g.cam2_from_cam1 ? 8 : 0) |
                   (g.camera1 ? 16 : 0) | (g.camera2 ? 32 : 0);
  d.insert(d.end(), {static_cast<double>(a), static_cast<double>(b), static_cast<double>(g.config), g.tri_angle,
                     static_cast<double>(mask)});
  if (g.E) PutMatrix(d, *g.E);
  if (g.F) PutMatrix(d, *g.F);
  if (g.H) PutMatrix(d, *g.H);
  if (g.cam2_from_cam1) {
    const Eigen::Quaterniond q(g.cam2_from_cam1->rotation());
    const Eigen::Vector3d t(g.cam2_from_cam1->translation());
    d.insert(d.end(), {q.w(), q.x(), q.y(), q.z(), t(0), t(1), t(2)});
  }
  if (g.camera1) PutCamera(d, *g.camera1);
  if (g.camera2) PutCamera(d, *g.camera2);
  d.push_back(static_cast<double>(g.inlier_matches.size()));
  for (const FeatureMatch& m : g.inlier_matches) {
    u.push_back(m.point2D_idx1);
    u.push_back(m.point2D_idx2);
  }
}

struct Reader {
  const double* d;
  size_t i = 0;
  double next() { return d[i++]; }
  Eigen::Matrix3d matrix() {
    Eigen::Matrix3d m;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) m(r, c) = next();
    return m;
  }
  Camera camera() {
    Camera cam;
    cam.model_id = static_cast<CameraModelId>(static_cast<int>(next()));
    cam.width = static_cast<size_t>(next());
    cam.height = static_cast<size_t>(next());
    cam.has_prior_focal_length = next() != 0;
    cam.params.resize(static_cast<size_t>(next()));
    for (double& p : cam.params) p = next();
    return cam;
  }
};

// --- live preview while the global mapper runs
// Calls Module.onPreview(stage, poses, points) from inside cw_map_run; the
// worker posts it to the page right away (the page runs on another thread).
EM_JS(void, cw_js_preview, (int stage, const double* poses, int num_poses, const float* points, int num_points), {
  if (Module.onPreview) {
    // Pointers above 2 GB arrive as negative numbers: read them as unsigned.
    poses >>>= 0;
    points >>>= 0;
    Module.onPreview(stage, HEAPF64.slice(poses / 8, poses / 8 + 13 * num_poses),
                     HEAPF32.slice(points / 4, points / 4 + 6 * num_points));
  }
});

/** Per input image: registered (0/1), R (row-major, world → camera), t. */
std::vector<double> PosesOf(const Reconstruction& rec, const std::vector<image_t>& image_ids) {
  std::vector<double> poses(image_ids.size() * 13, 0);
  for (size_t i = 0; i < image_ids.size(); ++i) {
    if (!rec.ExistsImage(image_ids[i])) continue;
    const Image& image = rec.Image(image_ids[i]);
    if (!image.HasPose()) continue;
    const Rigid3d pose = image.CamFromWorld();
    const Eigen::Matrix3d R = pose.rotation().toRotationMatrix();
    double* out = &poses[13 * i];
    out[0] = 1;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) out[1 + 3 * r + c] = R(r, c);
    for (int k = 0; k < 3; ++k) out[10 + k] = pose.translation()(k);
  }
  return poses;
}

/** Sends the in-progress reconstruction (at most ~30k points) to the page. */
void SendPreview(int stage, const Reconstruction& rec, const std::vector<image_t>& image_ids) {
  const std::vector<double> poses = PosesOf(rec, image_ids);
  const size_t n = rec.NumPoints3D(), stride = std::max<size_t>(1, n / 30000);
  std::vector<float> points;
  points.reserve(6 * (n / stride + 1));
  size_t k = 0;
  for (const auto& [id, point] : rec.Points3D()) {
    if (k++ % stride) continue;
    points.insert(points.end(), {static_cast<float>(point.xyz(0)), static_cast<float>(point.xyz(1)),
                                 static_cast<float>(point.xyz(2)), static_cast<float>(point.color(0)),
                                 static_cast<float>(point.color(1)), static_cast<float>(point.color(2))});
  }
  cw_js_preview(stage, poses.data(), static_cast<int>(image_ids.size()), points.data(),
                static_cast<int>(points.size() / 6));
}

// --- parallel verification (a worker without a database)
std::vector<double> g_ver_d;
std::vector<uint32_t> g_ver_u;
bool g_verified = false;  // the mapping database already has its two-view geometries
// --- parallel relative-pose re-estimation after the view-graph calibration
bool g_calibrated = false;       // calibration done by cw_map_calibrate
std::vector<uint32_t> g_cal_pairs;  // input indices a, b of the pairs to re-estimate
std::vector<double> g_cal_camera;   // the calibrated camera (PutCamera layout)

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* cw_error() { return g_error.c_str(); }

/** SIFT (COLMAP defaults, CPU) on an RGB image. Returns the number of features. */
EMSCRIPTEN_KEEPALIVE int cw_extract(const uint8_t* rgb, int width, int height) {
  return Guard([&] {
    InitLogging();
    if (!g_extractor) {
      FeatureExtractionOptions options(FeatureExtractorType::SIFT);
      options.use_gpu = false;
      options.num_threads = 1;
      g_extractor = FeatureExtractor::Create(options);
      THROW_CHECK_NOTNULL(g_extractor);
    }
    Bitmap bitmap(width, height, /*as_rgb=*/true);
    std::copy(rgb, rgb + static_cast<size_t>(width) * height * 3, bitmap.RowMajorData().begin());
    const Bitmap grey = bitmap.CloneAsGrey();
    FeatureKeypoints keypoints;
    THROW_CHECK(g_extractor->Extract(grey, &keypoints, &g_descriptors));
    g_keypoints.resize(keypoints.size() * 6);
    for (size_t i = 0; i < keypoints.size(); ++i) {
      const FeatureKeypoint& k = keypoints[i];
      const float v[6] = {k.x, k.y, k.a11, k.a12, k.a21, k.a22};
      std::copy(v, v + 6, g_keypoints.begin() + 6 * i);
    }
    return static_cast<int>(keypoints.size());
  });
}

EMSCRIPTEN_KEEPALIVE const float* cw_keypoints() { return g_keypoints.data(); }
EMSCRIPTEN_KEEPALIVE const uint8_t* cw_descriptors() { return g_descriptors.data.data(); }

/** New in-memory database with one shared camera (focal 1.2 × max side, as
 *  `colmap feature_extractor`). `model`: 0 SIMPLE_PINHOLE, 1 SIMPLE_RADIAL,
 *  2 RADIAL, 3 OPENCV. Distortion parameters start at 0 and are refined by the
 *  global mapper's bundle adjustment. */
EMSCRIPTEN_KEEPALIVE int cw_map_begin(int width, int height, int model) {
  return Guard([&] {
    InitLogging();
    g_db = Database::Open(":memory:");
    g_verified = false;
    g_calibrated = false;
    g_camera = InitialCamera(width, height, model);
    g_camera.camera_id = g_db->WriteCamera(g_camera);
    Rig rig;
    rig.AddRefSensor(g_camera.SensorId());
    g_rig_id = g_db->WriteRig(rig);
    g_image_ids.clear();
    return 0;
  });
}

/** Adds the next image (input index = call order) with its keypoints (n × 6). */
EMSCRIPTEN_KEEPALIVE int cw_map_image(const char* name, const float* keypoints, int n) {
  return Guard([&] {
    Image image;
    image.SetName(name);
    image.SetCameraId(g_camera.camera_id);
    image.SetImageId(g_db->WriteImage(image));
    Frame frame;
    frame.SetRigId(g_rig_id);
    frame.AddDataId(image.DataId());
    g_db->WriteFrame(frame);
    FeatureKeypoints kps(n);
    for (int i = 0; i < n; ++i) {
      const float* k = keypoints + 6 * i;
      kps[i] = FeatureKeypoint(k[0], k[1], k[2], k[3], k[4], k[5]);
    }
    g_db->WriteKeypoints(image.ImageId(), kps);
    g_image_ids.push_back(image.ImageId());
    return static_cast<int>(g_image_ids.size()) - 1;
  });
}

/** Raw matches between input images a and b (n pairs of keypoint indices). */
EMSCRIPTEN_KEEPALIVE int cw_map_matches(int a, int b, const uint32_t* matches, int n) {
  return Guard([&] {
    FeatureMatches m(n);
    for (int i = 0; i < n; ++i) {
      m[i].point2D_idx1 = matches[2 * i];
      m[i].point2D_idx2 = matches[2 * i + 1];
    }
    g_db->WriteMatches(g_image_ids.at(a), g_image_ids.at(b), m);
    return 0;
  });
}

/**
 * Geometric verification of some pairs, without a database (one of several
 * parallel workers). `keypoints`: the images' keypoints (n × 6) back to back,
 * `offsets`: start of each image in keypoints (in keypoints, num_images + 1
 * entries). `pairs`: per pair local a, local b, tag a, tag b, match count;
 * `matches`: the pairs' raw matches back to back. Results (cw_ver_*) carry the
 * tags. Same camera and seed as the mapping worker, so the result equals the
 * sequential verification. Returns the number of pairs.
 */
EMSCRIPTEN_KEEPALIVE int cw_verify(int width, int height, int model, const float* keypoints, const int32_t* offsets,
                                   int num_images, const uint32_t* pairs, int num_pairs, const uint32_t* matches,
                                   int seed, const double* calibrated, int calibrated_size) {
  return Guard([&] {
    InitLogging();
    SetPRNGSeed(seed);
    // With a calibrated camera: the relative-pose re-estimation of the
    // view-graph calibration (ReestimateRelativePoses), same options.
    const bool reestimate = calibrated_size > 0;
    const Camera camera = reestimate ? Reader{calibrated}.camera() : InitialCamera(width, height, model);
    TwoViewGeometryOptions geometry;
    geometry.ransac_options.random_seed = seed;
    if (reestimate) {
      const ViewGraphCalibrationOptions calibration;
      geometry.compute_relative_pose = true;
      geometry.ransac_options.max_error = calibration.relpose_max_error;
      geometry.min_num_inliers = calibration.relpose_min_num_inliers;
      geometry.min_inlier_ratio = calibration.relpose_min_inlier_ratio;
    }
    std::vector<std::vector<Eigen::Vector2d>> points(num_images);
    for (int i = 0; i < num_images; ++i) {
      for (int k = offsets[i]; k < offsets[i + 1]; ++k) points[i].emplace_back(keypoints[6 * k], keypoints[6 * k + 1]);
    }
    g_ver_d.clear();
    g_ver_u.clear();
    size_t at = 0;
    for (int p = 0; p < num_pairs; ++p) {
      const uint32_t* pr = pairs + 5 * p;
      FeatureMatches m(pr[4]);
      for (uint32_t k = 0; k < pr[4]; ++k, ++at) {
        m[k].point2D_idx1 = matches[2 * at];
        m[k].point2D_idx2 = matches[2 * at + 1];
      }
      if (reestimate) {
        PutGeometry(g_ver_d, g_ver_u, static_cast<int>(pr[2]), static_cast<int>(pr[3]),
                    EstimateCalibratedTwoViewGeometry(camera, points[pr[0]], camera, points[pr[1]], m, geometry));
        continue;
      }
      TwoViewGeometry tvg;
      if (m.size() < static_cast<size_t>(geometry.min_num_inliers)) {
        tvg.config = TwoViewGeometry::DEGENERATE;
      } else {
        tvg = EstimateTwoViewGeometry(camera, points[pr[0]], camera, points[pr[1]], m, geometry);
      }
      if (tvg.config == TwoViewGeometry::UNDEFINED) continue;
      if (tvg.config == TwoViewGeometry::DEGENERATE ||
          tvg.inlier_matches.size() < static_cast<size_t>(geometry.min_num_inliers)) {
        tvg = TwoViewGeometry();
        tvg.config = TwoViewGeometry::DEGENERATE;
      }
      PutGeometry(g_ver_d, g_ver_u, static_cast<int>(pr[2]), static_cast<int>(pr[3]), tvg);
    }
    return num_pairs;
  });
}

EMSCRIPTEN_KEEPALIVE const double* cw_ver_d() { return g_ver_d.data(); }
EMSCRIPTEN_KEEPALIVE int cw_ver_d_size() { return static_cast<int>(g_ver_d.size()); }
EMSCRIPTEN_KEEPALIVE const uint32_t* cw_ver_u() { return g_ver_u.data(); }
EMSCRIPTEN_KEEPALIVE int cw_ver_u_size() { return static_cast<int>(g_ver_u.size()); }

/** Writes two-view geometries from cw_verify (tags = input indices) to the
 *  mapping database; cw_map_run then skips its own verification. */
EMSCRIPTEN_KEEPALIVE int cw_map_geometries(const double* d, int nd, const uint32_t* u, int update) {
  return Guard([&] {
    Reader r{d};
    size_t ui = 0;
    int count = 0;
    DatabaseTransaction transaction(g_db.get());
    while (r.i < static_cast<size_t>(nd)) {
      const int a = static_cast<int>(r.next()), b = static_cast<int>(r.next());
      TwoViewGeometry g;
      g.config = static_cast<int>(r.next());
      g.tri_angle = r.next();
      const int mask = static_cast<int>(r.next());
      if (mask & 1) g.E = r.matrix();
      if (mask & 2) g.F = r.matrix();
      if (mask & 4) g.H = r.matrix();
      if (mask & 8) {
        const double qw = r.next(), qx = r.next(), qy = r.next(), qz = r.next();
        const double tx = r.next(), ty = r.next(), tz = r.next();
        g.cam2_from_cam1 = Rigid3d(Eigen::Quaterniond(qw, qx, qy, qz), Eigen::Vector3d(tx, ty, tz));
      }
      if (mask & 16) g.camera1 = r.camera();
      if (mask & 32) g.camera2 = r.camera();
      g.inlier_matches.resize(static_cast<size_t>(r.next()));
      for (FeatureMatch& m : g.inlier_matches) {
        m.point2D_idx1 = u[ui++];
        m.point2D_idx2 = u[ui++];
      }
      if (update) {
        g_db->UpdateTwoViewGeometry(g_image_ids.at(a), g_image_ids.at(b), g);
      } else {
        g_db->WriteTwoViewGeometry(g_image_ids.at(a), g_image_ids.at(b), g);
      }
      ++count;
    }
    if (!update) g_verified = true;
    return count;
  });
}

/**
 * View-graph calibration without its relative-pose re-estimation, which the
 * page then spreads over workers (cw_verify with the calibrated camera) and
 * writes back with cw_map_geometries(update = 1). The pairs to re-estimate
 * (cw_cal_pairs) are those the calibration kept, as COLMAP's
 * ReestimateRelativePoses would get them. Returns their number.
 */
EMSCRIPTEN_KEEPALIVE int cw_map_calibrate(int seed) {
  return Guard([&] {
    SetPRNGSeed(seed);
    Timer timer;
    timer.Start();
    std::unordered_map<image_pair_t, bool> candidates;
    for (const auto& [pair_id, tvg] : g_db->ReadTwoViewGeometries()) {
      candidates[pair_id] =
          tvg.config == TwoViewGeometry::CALIBRATED || tvg.config == TwoViewGeometry::UNCALIBRATED;
    }
    ViewGraphCalibrationOptions calibration;
    calibration.random_seed = seed;
    calibration.reestimate_relative_pose = false;
    if (!CalibrateViewGraph(calibration, g_db.get())) {
      std::fprintf(stderr, "[colmap] view graph calibration failed, continuing without it\n");
    }
    std::unordered_map<image_t, uint32_t> index;
    for (size_t i = 0; i < g_image_ids.size(); ++i) index[g_image_ids[i]] = static_cast<uint32_t>(i);
    g_cal_pairs.clear();
    for (const auto& [pair_id, tvg] : g_db->ReadTwoViewGeometries()) {
      const auto it = candidates.find(pair_id);
      if (it == candidates.end() || !it->second || tvg.config != TwoViewGeometry::CALIBRATED) continue;
      const auto [id1, id2] = PairIdToImagePair(pair_id);
      g_cal_pairs.push_back(index.at(id1));
      g_cal_pairs.push_back(index.at(id2));
    }
    g_cal_camera.clear();
    PutCamera(g_cal_camera, g_db->ReadCamera(g_camera.camera_id));
    g_calibrated = true;
    std::fprintf(stderr, "[colmap] focal length calibration in %.1f s\n", timer.ElapsedSeconds());
    return static_cast<int>(g_cal_pairs.size() / 2);
  });
}

EMSCRIPTEN_KEEPALIVE const uint32_t* cw_cal_pairs() { return g_cal_pairs.data(); }
EMSCRIPTEN_KEEPALIVE const double* cw_cal_camera() { return g_cal_camera.data(); }
EMSCRIPTEN_KEEPALIVE int cw_cal_camera_size() { return static_cast<int>(g_cal_camera.size()); }

/** Geometric verification, view-graph calibration and the global mapper, all
 *  seeded with `seed`. Returns the number of registered images. */
EMSCRIPTEN_KEEPALIVE int cw_map_run(int seed) {
  return Guard([&] {
    SetPRNGSeed(seed);
    Timer timer;
    timer.Start();
    // `colmap geometric_verifier` on every matched pair (unless done in parallel)
    if (!g_verified) {
    TwoViewGeometryOptions geometry;
    geometry.ransac_options.random_seed = seed;
    std::unordered_map<image_t, std::vector<Eigen::Vector2d>> points;
    for (const image_t id : g_image_ids) {
      const FeatureKeypoints kps = g_db->ReadKeypoints(id);
      auto& p = points[id];
      p.resize(kps.size());
      for (size_t i = 0; i < kps.size(); ++i) p[i] = {kps[i].x, kps[i].y};
    }
    {
      DatabaseTransaction transaction(g_db.get());
      for (auto& [pair_id, matches] : g_db->ReadAllMatches()) {
        const auto [id1, id2] = PairIdToImagePair(pair_id);
        TwoViewGeometry tvg;
        if (matches.size() < static_cast<size_t>(geometry.min_num_inliers)) {
          tvg.config = TwoViewGeometry::DEGENERATE;
        } else {
          tvg = EstimateTwoViewGeometry(g_camera, points[id1], g_camera, points[id2], matches, geometry);
        }
        if (tvg.config == TwoViewGeometry::UNDEFINED) continue;
        if (tvg.config == TwoViewGeometry::DEGENERATE ||
            tvg.inlier_matches.size() < static_cast<size_t>(geometry.min_num_inliers)) {
          tvg = TwoViewGeometry();
          tvg.config = TwoViewGeometry::DEGENERATE;
        }
        g_db->WriteTwoViewGeometry(id1, id2, tvg);
      }
    }
    std::fprintf(stderr, "[colmap] geometric verification in %.1f s\n", timer.ElapsedSeconds());
    }
    // `colmap view_graph_calibrator`, seeded (natively it is not), unless done
    // by cw_map_calibrate with the re-estimation in parallel workers
    if (!g_calibrated) {
    timer.Restart();
    ViewGraphCalibrationOptions calibration;
    calibration.random_seed = seed;
    if (!CalibrateViewGraph(calibration, g_db.get())) {
      std::fprintf(stderr, "[colmap] view graph calibration failed, continuing without it\n");
    }
    std::fprintf(stderr, "[colmap] view graph calibration in %.1f s\n", timer.ElapsedSeconds());
    }
    // `colmap global_mapper`
    timer.Restart();
    GlobalPipelineOptions options;
    options.num_threads = 1;
    options.random_seed = seed;
    auto manager = std::make_shared<ReconstructionManager>();
    // Live preview. Stage: 1 global positioning, 2–4 refinement iterations,
    // 5 retriangulation and final refinement. Solver iterations update the
    // reconstruction in place and send at most one preview per second; the
    // mapper's model updates (end of each stage) always send one.
    int model_updates = 0;
    double last_preview = -1e9;
    auto preview = [&](const Reconstruction& rec, bool force) {
      const double now = emscripten_get_now();
      if (!force && now - last_preview < 1000) return;
      last_preview = now;
      try {
        SendPreview(std::min(model_updates + 1, 5), rec, g_image_ids);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[colmap] preview failed: %s\n", e.what());
      }
    };
    GlobalPositioningProgressHook = [&](const Reconstruction& rec) { preview(rec, false); };
    auto manager_rec = [&]() -> Reconstruction* {
      return manager->Size() ? manager->Get(manager->Size() - 1).get() : nullptr;
    };
    options.mapper.bundle_adjustment.check_if_stopped = [&] {
      if (Reconstruction* rec = manager_rec()) preview(*rec, false);
      return false;
    };
    if (options.mapper.bundle_adjustment.ceres) {
      options.mapper.bundle_adjustment.ceres->solver_options.update_state_every_iteration = true;
    }
    GlobalPipeline pipeline(options, g_db, manager);
    pipeline.AddCallback(GlobalPipeline::MODEL_UPDATE_CALLBACK, [&] {
      ++model_updates;
      if (Reconstruction* rec = manager_rec()) preview(*rec, true);
    });
    try {
      pipeline.Run();
    } catch (...) {
      GlobalPositioningProgressHook = nullptr;
      throw;
    }
    GlobalPositioningProgressHook = nullptr;
    std::fprintf(stderr, "[colmap] global mapper in %.1f s\n", timer.ElapsedSeconds());

    g_poses.assign(g_image_ids.size() * 13, 0);
    g_points.clear();
    g_tracks.clear();
    if (manager->Size() == 0) return 0;
    const auto rec = manager->Get(0);
    std::unordered_map<image_t, int> index;
    for (size_t i = 0; i < g_image_ids.size(); ++i) index[g_image_ids[i]] = static_cast<int>(i);
    const Camera& cam = rec->Cameras().begin()->second;
    g_camera_model_id = static_cast<int>(cam.model_id);
    g_camera_params = cam.params;
    int registered = 0;
    for (const image_t id : rec->RegImageIds()) {
      const Image& image = rec->Image(id);
      const Rigid3d pose = image.CamFromWorld();
      const Eigen::Matrix3d R = pose.rotation().toRotationMatrix();
      double* out = &g_poses[13 * index.at(id)];
      out[0] = 1;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out[1 + 3 * r + c] = R(r, c);
      for (int k = 0; k < 3; ++k) out[10 + k] = pose.translation()(k);
      ++registered;
    }
    for (const auto& [point_id, point] : rec->Points3D()) {
      g_points.insert(g_points.end(), {point.xyz(0), point.xyz(1), point.xyz(2), point.error});
      g_tracks.push_back(static_cast<int32_t>(point.track.Length()));
      for (const auto& el : point.track.Elements()) {
        g_tracks.push_back(index.at(el.image_id));
        g_tracks.push_back(static_cast<int32_t>(el.point2D_idx));
      }
    }
    return registered;
  });
}

EMSCRIPTEN_KEEPALIVE int cw_res_camera_model() { return g_camera_model_id; }
EMSCRIPTEN_KEEPALIVE int cw_res_camera_num_params() { return static_cast<int>(g_camera_params.size()); }
EMSCRIPTEN_KEEPALIVE const double* cw_res_camera() { return g_camera_params.data(); }
EMSCRIPTEN_KEEPALIVE const double* cw_res_poses() { return g_poses.data(); }
EMSCRIPTEN_KEEPALIVE int cw_res_num_points() { return static_cast<int>(g_points.size() / 4); }
EMSCRIPTEN_KEEPALIVE const double* cw_res_points() { return g_points.data(); }
EMSCRIPTEN_KEEPALIVE int cw_res_tracks_size() { return static_cast<int>(g_tracks.size()); }
EMSCRIPTEN_KEEPALIVE const int32_t* cw_res_tracks() { return g_tracks.data(); }

/** Frees the database and results. */
EMSCRIPTEN_KEEPALIVE void cw_map_end() {
  g_db.reset();
  std::vector<double>().swap(g_poses);
  std::vector<double>().swap(g_points);
  std::vector<int32_t>().swap(g_tracks);
}

}  // extern "C"
