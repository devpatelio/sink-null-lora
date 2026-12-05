# Dependency revisions and local changes

Clone the upstream repositories from the root of this checkout, then apply the local changes at the pinned revisions:

```sh
git clone https://github.com/NovaSky-AI/SkyRL.git SkyRL
git -C SkyRL checkout 38f9fc6c71450550ead64682780d3c4741dbddb1
git -C SkyRL apply ../patches/skyrl_local_38f9fc6c.patch

git clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git Megatron-Bridge
git -C Megatron-Bridge checkout ac435bacf28ebce7227946efb11db05544988715
git -C Megatron-Bridge apply ../patches/megatron_bridge_ac435bac.patch
git -C Megatron-Bridge submodule update --init --recursive
```

`skyrl_local_38f9fc6c.patch` captures the current local SkyRL changes and supersedes the earlier `skyrl_main_38f9fc6c.patch` for this checkout. The separate `skyrl_pr1884_d45a7eb8.patch` is for the historical PR #1884 rerun at revision `d45a7eb8`.

The DeepSeek-V2 GRPO logs and metrics are in `results/dsv2_grpo/`. Its adapter checkpoints are stored locally because they exceed GitHub's per-file limit.
