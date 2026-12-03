"""Apply a narrowly scoped, reproducible evaluation patch to pinned OpenSplat."""
import argparse
from pathlib import Path

PATCHES = [
    ('        ("val", "Withhold a camera shot for validating the scene loss")',
     '        ("eval-only", "Render all input cameras without optimization; requires resume and default world coordinates", cxxopts::value<std::string>()->default_value(""))\n        ("val", "Withhold a camera shot for validating the scene loss")'),
    ('        for (; step <= numIters; step++){', '''        const std::string evalDirectory = result["eval-only"].as<std::string>();
        if (!evalDirectory.empty()) {
            if (resume.empty() || !keepCrs) throw std::runtime_error("Evaluation requires --resume and forbids --center");
            torch::NoGradGuard noGrad;
            fs::create_directories(evalDirectory);
            // Model::loadPly maps world-coordinate means/scales into this input's normalization.
            for (Camera &evalCam : inputData.cameras) {
                torch::Tensor prediction = model.forward(evalCam, numIters);
                FrameLease reference = images.acquire(evalCam, model.getDownscaleFactor(numIters));
                cv::Mat render = tensorToImage(prediction.detach().cpu());
                cv::Mat truth = tensorToImage(toUnitFloat(reference->image).detach().cpu());
                cv::cvtColor(render, render, cv::COLOR_RGB2BGR);
                cv::cvtColor(truth, truth, cv::COLOR_RGB2BGR);
                const std::string stem = fs::path(evalCam.filePath).stem().string();
                if (!cv::imwrite((fs::path(evalDirectory) / (stem + "_render.png")).string(), render) ||
                    !cv::imwrite((fs::path(evalDirectory) / (stem + "_gt.png")).string(), truth))
                    throw std::runtime_error("Could not save evaluation images");
            }
            return 0;
        }

        for (; step <= numIters; step++){'''),
    ('            if (step % displayStep == 0) {', '            if (true) { // Persist every training loss in captured stdout.')
]

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('.upstream/opensplat'))
    args = p.parse_args()
    path = args.source / 'opensplat.cpp'
    text = path.read_text()
    if '("eval-only",' in text:
        raise SystemExit('Evaluation patch already present; no changes made.')
    for before, after in PATCHES:
        if text.count(before) != 1:
            raise RuntimeError(f'Unexpected upstream source: {before!r}')
        text = text.replace(before, after)
    path.write_text(text)
    print('Applied evaluation-only and per-step loss logging patch.')
