docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /home/matteogu/assignment_1/:/docker_workspace/ \
  -v /home/huggingface_cache/huggingface:/root/.cache/huggingface \
  -v /home/matteogu/.netrc:/root/.netrc \
  -v /home/checkpoints/:/docker_workspace/Automodel/checkpoints/ \
  nvcr.io/nvidia/nemo-automodel:25.11 \
  bash -c 'cd /docker_workspace/Automodel && export PYTHONPATH=$(pwd):/opt/Automodel:$PYTHONPATH && export NEMO_ENABLE_USER_MODULES=1 && torchrun --nproc-per-node=8 --nnodes=1 nemo_automodel/recipes/llm/benchmark.py --config /docker_workspace/submission/wandb_pp.yaml'