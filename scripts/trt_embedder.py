"""Minimal TensorRT runtime for the exported embedding engine.

Uses PyTorch CUDA tensors as the engine's input/output buffers, so no extra
dependency (pycuda / cuda-python) is needed. TensorRT's Python bindings ship with
JetPack in the system site-packages; they are appended to sys.path (after the
venv's own packages) only if not importable already.

    from trt_embedder import TRTEmbedder
    embedder = TRTEmbedder("classification_results/<run>/export/embedding_<backbone>_fp16.engine")
    emb = embedder(images)          # images: float tensor (N, 3, 224, 224), normalized; any N
"""
import sys

import torch

try:
    import tensorrt as trt
except ImportError:
    sys.path.append("/usr/lib/python3.10/dist-packages")   # JetPack system package
    import tensorrt as trt

_TRT_TO_TORCH = {trt.float32: torch.float32, trt.float16: torch.float16}


class TRTEmbedder:
    def __init__(self, engine_path, device="cuda:0"):
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {engine_path} (built for another GPU/TensorRT version?)")
        self.context = self.engine.create_execution_context()
        self.input_name, self.output_name = "image", "embedding"
        self.max_batch = self.engine.get_tensor_profile_shape(self.input_name, 0)[2][0]
        self.out_dtype = _TRT_TO_TORCH[self.engine.get_tensor_dtype(self.output_name)]
        self.in_dtype = _TRT_TO_TORCH[self.engine.get_tensor_dtype(self.input_name)]
        self.stream = torch.cuda.Stream(self.device)   # TensorRT prefers a non-default stream

    @torch.no_grad()
    def __call__(self, images):
        """Embed a batch of preprocessed images; splits into chunks of at most max_batch."""
        outs = [self._run(chunk) for chunk in torch.split(images, self.max_batch)]
        return torch.cat(outs, 0)

    def _run(self, x):
        self.stream.wait_stream(torch.cuda.current_stream(self.device))   # inputs made on the caller's stream
        with torch.cuda.stream(self.stream):
            x = x.to(self.device, self.in_dtype).contiguous()
            self.context.set_input_shape(self.input_name, tuple(x.shape))
            out = torch.empty(tuple(self.context.get_tensor_shape(self.output_name)),
                              dtype=self.out_dtype, device=self.device)
            self.context.set_tensor_address(self.input_name, x.data_ptr())
            self.context.set_tensor_address(self.output_name, out.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()
        return out.float()


class TRTMultiheadAdapter:
    """Drop-in for MultiheadModel inside the benchmark's MetricEmbeddingEvaluator,
    which only needs eval(), get_embedding() and get_original_n_classes()."""

    def __init__(self, embedder, n_original_classes):
        self.embedder = embedder
        self.n_original_classes = n_original_classes

    def eval(self):
        return self

    def get_embedding(self, x, **kwargs):
        return self.embedder(x)

    def get_original_n_classes(self):
        return self.n_original_classes
