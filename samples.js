window.LKRL_SAMPLES = [
  {
    id: "building-01",
    title: "Urban architecture",
    frames: 20,
    scale: "2× reconstruction",
    notes: "4032 × 3024 RAW input → 8064 × 6048 RGB output. Apple M1, Vulkan, 17.173 s merge time.",
    defaultRight: 1,
    methods: [
      {
        label: "Single frame",
        src: "samples/building-01/single.png"
      },
      {
        label: "LK-R Lite 2×",
        src: "samples/building-01/lkr-lite-2x.png"
      }
    ]
  }
];
