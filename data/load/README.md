# Load inputs

需要：

```text
historic_load_hourly_2016_2023_county.h5
population/landscan_population_<year>_us.tif
boundaries/county/<county shapefile及.shx/.dbf/.prj等配套文件>
```

负荷年 `y` 必须存在 LandScan `y-1`，不允许用同年或未来人口替代。

当前默认目标是 2020 年一季度。项目已链接的县级负荷 HDF5 覆盖该时段，并且必须使用 LandScan 2019。

OEDI 文件使用 Connecticut 规划区 FIPS `09110–09190`，因此全国运行应使用包含这些规划区的 2023 或更新版 Census county-equivalent boundary。旧版 2019 边界中的八个 Connecticut 县与 OEDI 列不一致，程序会拒绝静默错配。
