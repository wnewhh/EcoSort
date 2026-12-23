"""网页交互回归检查，不需要真实权重或相机。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "需安装网页依赖")
class WebControls(unittest.TestCase):
    """在隔离目录模拟不同版本和缺少模型的场景。"""

    def test_controls(self):
        """仅保留两种任务，确认门槛不对外显示，选项无时间戳。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"ECOSORT_DET": directory, "DEEPSEEK_API_KEY": "", "ECOSORT_SEMANTIC": "0"}):
                import sys

                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
                import recognition

                with patch.object(recognition, "ROOT_DATA", root):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "scripts/app.py")
                    )
                    app.run(timeout=40)
                    self.assertFalse(app.exception)
                    self.assertFalse(app.selectbox[0].options)
                    for run in [
                        "boost_20261217_160000",
                        "boost_20261217_150000",
                        "formal/yolo11n_20261217_120000/detect",
                    ]:
                        path = root / "runs" / run / "weights/best.pt"
                        path.parent.mkdir(parents=True)
                        path.touch()
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.radio[1].options, ["单物品识别", "多物品检测"])
                    self.assertEqual(app.selectbox[0].label, "模型选择")
                    self.assertEqual(
                        app.selectbox[0].options,
                        ["YOLO11n 增强版", "YOLO11n 增强版 · 备选 1", "YOLO11n 基础版"],
                    )
                    app.selectbox[0].select("YOLO11n 基础版").run()
                    app.radio[1].set_value("多物品检测").run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.slider)
                    self.assertEqual(app.selectbox[0].value, "YOLO11n 基础版")

    def test_single_classifier(self):
        """正式模型选择和推理在单物品入口执行，多物品只提供检测器。"""
        import sys
        import io
        from PIL import Image

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import recognition

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/formal/four_20261217"
            rows = ["model,macro_f1"]
            for i, model in enumerate(
                ["resnet18", "efficientnet_b0", "mobilenet_v3_small"]
            ):
                folder = run / model
                folder.mkdir(parents=True)
                (folder / "best.pth").touch()
                (folder / "val_predictions.csv").touch()
                rows.append(f"{model},{[0.91, 0.96, 0.9][i]}")
            (run / "comparison.csv").write_text("\n".join(rows))
            y = root / "runs/boost_123/weights/best.pt"
            y.parent.mkdir(parents=True)
            y.touch()
            pic = io.BytesIO()
            Image.new("RGB", (128, 128)).save(pic, "PNG")
            with patch.dict(os.environ, {"ECOSORT_DET": directory, "DEEPSEEK_API_KEY": "", "ECOSORT_SEMANTIC": "0"}), patch.object(
                recognition, "ROOT_DATA", root
            ), patch.object(recognition, "Classifier") as cls, patch(
                "streamlit.file_uploader", return_value=pic
            ):
                # 复核模式需三个不同模型身份，模拟各自的门槛和预测。
                created = []

                def fake_classifier(folder, device):
                    """只替换推理，保留投票、页面展示和模型切换逻辑。"""
                    model = Mock()
                    model.name = folder.name
                    model.cal = {}
                    model.predict.return_value = dict(
                        accepted=True, prediction="可回收物", confidence=0.97,
                        ms=10, threshold=0.8, probabilities={"可回收物": 0.97},
                    )
                    created.append(model)
                    return model

                cls.side_effect = fake_classifier
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "scripts/app.py")
                ).run(timeout=40)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(
                    app.selectbox[0].options,
                    [
                        "多模型复核",
                        "EfficientNet-B0",
                        "ResNet18",
                        "MobileNetV3-Small",
                        "YOLO11n 增强版",
                    ],
                )
                self.assertEqual(app.selectbox[0].value, "多模型复核")
                self.assertEqual(len(created), 3)
                for model in created:
                    model.predict.assert_called_once()
                app.selectbox[0].select("EfficientNet-B0").run()
                self.assertFalse(app.error)
                self.assertEqual(cls.call_args.args[0], run / "efficientnet_b0")
                created[-1].predict.assert_called_once()
                app.selectbox[0].select("ResNet18").run()
                self.assertEqual(cls.call_args.args[0], run / "resnet18")
                with patch("streamlit.file_uploader", return_value=None):
                    app.radio[1].set_value("多物品检测").run()
                    self.assertEqual(app.selectbox[0].options, ["YOLO11n 增强版"])
                    self.assertFalse(app.exception)
