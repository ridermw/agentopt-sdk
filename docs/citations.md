# Credits & Citations

`hammer` is an independent MIT-licensed implementation built on the [GitHub Copilot SDK](https://github.com/github/copilot-sdk) and inspired by Microsoft Research's open-source [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) series. The minimal runtime prompt in `src/hammer/prompt.md` and the single-tool, editable-transcript, and resource-meter harness design are adapted from [Freehand](https://github.com/microsoft/FreeHand). Pre-edit transcript archiving and inner-ring payload snapshot invariants are informed by [persistgym](https://arxiv.org/abs/2610.26632).

This repository is not affiliated with or sponsored by Microsoft.

If you build on the underlying research, please cite the original papers:

```bibtex
@article{zeng2026freehand,
  title   = {Freehand: The Bitter Lesson Comes to Agent Harnesses},
  author  = {Zeng, Zezi and Zhao, Yuke and Tian, Muzhao and Yang, Yifan and Dai, Qi and Liu, Bei and Qiu, Kai
             and Zhao, Xinyi and Tian, Yurun and Li, Ji and Zhuang, Bohan and Zhu, Jihua and Luo, Chong},
  journal = {arXiv preprint arXiv:2612.02442},
  year    = {2026}
}

@article{yang2026skillopt,
  title   = {SkillOpt: Executive Strategy for Self-Evolving Agent Skills},
  author  = {Yang, Yifan and Gong, Ziyang and Huang, Weiquan and Yang, Qihao and Zhou, Ziwei and Huang, Zisu
             and Li, Yan and Gao, Xuemei and Dai, Qi and Liu, Bei and others},
  journal = {arXiv preprint arXiv:2605.23904},
  year    = {2026}
}

@article{huang2026skilllens,
  title         = {From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills},
  author        = {Zisu Huang and Jingwen Xu and Yifan Yang and Ziyang Gong and Qihao Yang and Muzhao Tian
                   and Xiaohua Wang and Changze Lv and Xuemei Gao and Qi Dai and Bei Liu and Kai Qiu
                   and Xue Yang and Dongdong Chen and Xiaoqing Zheng and Chong Luo},
  year          = {2026},
  eprint        = {2605.23899},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2605.23899}
}

@misc{fan2026resource2skill,
  title         = {{RESOURCE2SKILL}: Distilling Executable Agent Skills from Human-Created Multimodal Resources},
  author        = {Yijia Fan and Zonglin Di and Zimo Wen and Yifan Yang and Mingxi Cheng and Qi Dai and Bei Liu
                   and Kai Qiu and Yue Dong and Ji Li and Chong Luo},
  year          = {2026},
  eprint        = {2606.29538},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2606.29538}
}

@article{tian2026evalopt,
  title   = {EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback},
  author  = {Tian, Muzhao and Cheng, Anzhe and Zeng, Zezi and Yang, Yifan and Li, Yan and Gao, Xin
             and Huang, Zisu and Xu, Jingwen and Cheng, Mingxi and Liu, Bei and Qiu, Kai and Dai, Qi
             and Chen, Dong and Dong, Yue and Zheng, Xiaoqing and Luo, Chong},
  journal = {arXiv preprint arXiv:2612.02431},
  year    = {2026}
}

@article{huang2026envopt,
  title   = {EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training},
  author  = {Huang, Zisu and Zhang, Zicong and Xu, Jingwen and Wang, Rui and Yang, Yifan and Tian, Muzhao
             and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Chen, Dong and Zheng, Xiaoqing and Luo, Chong},
  journal = {arXiv preprint arXiv:2611.41901},
  year    = {2026}
}
```
