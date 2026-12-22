# Dataset structure report

Base path: `C:\Users\ramch\Downloads\cow_screening\raw`

Session folders found: **43**

Unique cow IDs parsed: **41**


## Sessions per cow

- 39 cow(s) have 1 session folder(s)
- 2 cow(s) have 2 session folder(s)

**NOTE:** 2 cow(s) appear in more than one session folder -- verify whether their illness level is stable across sessions or changes (relevant to whether a cow can legitimately land in two different label buckets):

  - **2 cow(s) have DIFFERENT levels across sessions:** {'00904': [1, 3], '05317': [4, 5]}

## Files per session folder

Files-per-folder distribution (folder count : how many folders have that many files):

- 1 folder(s) contain 13 file(s)
- 1 folder(s) contain 34 file(s)
- 1 folder(s) contain 48 file(s)
- 2 folder(s) contain 66 file(s)
- 1 folder(s) contain 120 file(s)
- 1 folder(s) contain 143 file(s)
- 1 folder(s) contain 233 file(s)
- 1 folder(s) contain 251 file(s)
- 1 folder(s) contain 253 file(s)
- 1 folder(s) contain 256 file(s)
- 1 folder(s) contain 257 file(s)
- 2 folder(s) contain 259 file(s)
- 1 folder(s) contain 260 file(s)
- 1 folder(s) contain 261 file(s)
- 1 folder(s) contain 262 file(s)
- 1 folder(s) contain 266 file(s)
- 2 folder(s) contain 269 file(s)
- 1 folder(s) contain 270 file(s)
- 3 folder(s) contain 271 file(s)
- 4 folder(s) contain 273 file(s)
- 1 folder(s) contain 275 file(s)
- 1 folder(s) contain 276 file(s)
- 2 folder(s) contain 277 file(s)
- 1 folder(s) contain 278 file(s)
- 1 folder(s) contain 281 file(s)
- 1 folder(s) contain 283 file(s)
- 1 folder(s) contain 287 file(s)
- 1 folder(s) contain 297 file(s)
- 1 folder(s) contain 379 file(s)
- 1 folder(s) contain 459 file(s)
- 1 folder(s) contain 512 file(s)
- 1 folder(s) contain 518 file(s)
- 1 folder(s) contain 544 file(s)
- 1 folder(s) contain 555 file(s)

File extensions seen: {'.csv': 11518}


## Illnessdegree_N tag distribution (parsed from filenames)

- level 1: 4787 file(s)
- level 2: 1038 file(s)
- level 3: 1630 file(s)
- level 4: 2432 file(s)
- level 5: 1631 file(s)

## Distinct file types found (grouped by normalized filename pattern)

Found **4** distinct file-type pattern(s) across the dataset. For each, below is: how many instances exist, whether they all share the same folder (i.e. is this one-file-per-session or one-file-per-leg/sensor-per-session), column-count consistency, and a content preview of up to 3 example instances.


### Type: `Illnessdegree_N_Leg_rearright_Acquisitiondata_#_#_#_Acquisitiontime_#_#_#.csv`  (5276 instance(s))

- Appears in 20 of 43 session folders
- Instances-per-folder for this type: {271: 1, 257: 1, 273: 3, 259: 1, 518: 1, 260: 1, 297: 1, 233: 1, 283: 1, 270: 1, 276: 1, 253: 1, 48: 1, 287: 1, 143: 1, 256: 1, 277: 1, 269: 1} (count : how many folders have that many)

**Sample: `00808_2/Illnessdegree_2_Leg_rearright_Acquisitiondata_05_08_2022_Acquisitiontime_03_48_24.csv`**

- Size: 1092.1 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 0.006407 -0.005253 0.001442 -0.969511 -0.191826 0.152485 0.009582 0.004901 -0.010839 -1.726799 0.193022 -0.862326
0.009993 0.005464 -0.004959 0.003376 -0.969499 -0.191914 0.152451 0.004566 0.004747 -0.009585 -1.726766 0.193112 -0.862256
0.019993 0.001220 -0.004214 0.004917 -0.969482 -0.192020 0.152423 0.005103 0.003049 -0.008901 -1.726740 0.193220 -0.862201
0.030305 -0.000228 -0.002952 -0.001098 -0.969468 -0.192124 0.152381 0.002741 0.004151 -0.009194 -1.726701 0.193326 -0.862144
0.039895 0.002554 -0.005547 -0.000091 -0.969457 -0.192201 0.152352 0.005769 0.001473 -0.007750 -1.726673 0.193404 -0.862095
```

**Sample: `00808_2/Illnessdegree_2_Leg_rearright_Acquisitiondata_05_08_2022_Acquisitiontime_03_49_54.csv`**

- Size: 1091.6 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.001833 -0.011314 -0.000313 -0.958342 -0.181221 0.220771 0.027024 -0.003813 0.015708 -1.797214 0.182228 0.149875
0.009949 -0.001959 -0.011211 0.000403 -0.958368 -0.181021 0.220821 0.027060 -0.001317 0.017330 -1.797257 0.182025 0.150104
0.020267 -0.000815 -0.013900 0.000219 -0.958399 -0.180837 0.220839 0.026003 0.001969 0.013692 -1.797269 0.181838 0.150328
0.029875 0.000896 -0.013512 0.002130 -0.958430 -0.180658 0.220848 0.026305 0.000296 0.012759 -1.797270 0.181655 0.150552
0.039859 -0.002662 -0.013871 -0.000673 -0.958459 -0.180479 0.220871 0.021675 -0.000185 0.011239 -1.797287 0.181474 0.150749
```

**Sample: `00808_2/Illnessdegree_2_Leg_rearright_Acquisitiondata_05_08_2022_Acquisitiontime_03_51_24.csv`**

- Size: 1098.3 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 0.005718 -0.009350 0.033188 -0.978146 -0.148240 0.145794 0.045181 -0.037446 -0.001341 -1.718759 0.148788 2.859009
0.010232 0.010626 -0.004638 0.039329 -0.978094 -0.148200 0.146178 0.062564 -0.038437 -0.002295 -1.719150 0.148748 2.859544
0.020223 0.014663 -0.006253 0.015164 -0.978041 -0.148159 0.146573 0.080292 -0.034854 -0.011443 -1.719553 0.148707 2.860265
0.029877 0.007533 -0.015140 -0.004342 -0.977977 -0.148185 0.146976 0.080648 -0.034607 -0.020976 -1.719965 0.148733 2.861085
0.040006 0.000455 -0.021343 -0.013057 -0.977903 -0.148259 0.147396 0.071621 -0.040222 -0.022147 -1.720397 0.148807 2.861864
```

**Column-count consistency check across all 5276 instance(s) of this type:**
- Consistent: every instance has 13 columns.

### Type: `Illnessdegree_N_Leg_rearleft_Acquisitiondata_#_#_#_Acquisitiontime_#_#_#.csv`  (4598 instance(s))

- Appears in 19 of 43 session folders
- Instances-per-folder for this type: {271: 2, 269: 1, 512: 1, 13: 1, 278: 1, 281: 1, 555: 1, 66: 2, 275: 1, 120: 1, 266: 1, 261: 1, 251: 1, 259: 1, 273: 1, 34: 1, 277: 1} (count : how many folders have that many)

**Sample: `00749_1/Illnessdegree_1_Leg_rearleft_Acquisitiondata_15_05_2022_Acquisitiontime_11_14_57.csv`**

- Size: 1081.4 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.004176 0.009016 -0.010837 0.198726 -0.978970 -0.046095 -0.009623 -0.002440 -0.002461 1.342876 1.365352 1.961828
0.009380 -0.004274 0.009195 -0.007622 0.198732 -0.978965 -0.046182 -0.010024 -0.000674 -0.000361 1.342465 1.365326 1.962236
0.019423 -0.003249 0.009390 -0.006027 0.198744 -0.978958 -0.046271 -0.009691 -0.002188 -0.001077 1.342056 1.365293 1.962639
0.029391 -0.004233 0.008987 -0.006628 0.198752 -0.978953 -0.046356 -0.010236 -0.004901 -0.003160 1.341657 1.365265 1.963019
0.039373 -0.002265 0.009896 -0.006834 0.198767 -0.978945 -0.046456 -0.009434 -0.005414 -0.001162 1.341199 1.365228 1.963449
```

**Sample: `00749_1/Illnessdegree_1_Leg_rearleft_Acquisitiondata_15_05_2022_Acquisitiontime_11_16_27.csv`**

- Size: 1086.6 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 0.015073 0.059352 0.030816 0.230975 -0.972314 -0.035456 0.231045 -0.095048 -0.076070 1.418477 1.334936 1.976357
0.010358 0.051708 0.069032 0.022434 0.231679 -0.972218 -0.033433 0.220986 -0.057841 -0.070324 1.427478 1.334526 1.966287
0.020031 0.043574 0.097975 0.005592 0.232260 -0.972145 -0.031462 0.193880 0.018497 -0.049943 1.436155 1.334215 1.957162
0.029986 0.059385 0.101439 -0.026325 0.232669 -0.972103 -0.029677 0.149217 0.076714 -0.029818 1.443931 1.334037 1.949700
0.039970 0.085253 0.102508 -0.051375 0.232954 -0.972078 -0.028228 0.107301 0.087192 -0.021933 1.450209 1.333930 1.944111
```

**Sample: `00749_1/Illnessdegree_1_Leg_rearleft_Acquisitiondata_15_05_2022_Acquisitiontime_11_17_57.csv`**

- Size: 1083.6 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.010777 0.007291 -0.011174 0.243870 -0.969706 -0.014036 -0.000675 0.001460 -0.007152 1.513305 1.324025 1.885968
0.010073 -0.011576 0.002603 -0.007861 0.243922 -0.969694 -0.014031 -0.000467 0.003541 -0.006404 1.513335 1.323974 1.885956
0.020067 -0.010508 0.006907 -0.009745 0.243952 -0.969686 -0.014002 0.000535 0.003399 -0.004981 1.513462 1.323944 1.885857
0.029951 -0.010471 0.008048 -0.010411 0.243992 -0.969676 -0.013999 -0.000661 0.005791 -0.006803 1.513486 1.323903 1.885867
0.039974 -0.008704 0.012373 -0.011080 0.244040 -0.969664 -0.014021 -0.004973 0.003471 -0.005228 1.513407 1.323852 1.885980
```

**Column-count consistency check across all 4598 instance(s) of this type:**
- Consistent: every instance has 13 columns.

### Type: `Illnessdegree_N_Leg_frontright_Acquisitiondata_#_#_#_Acquisitiontime_#_#_#.csv`  (1265 instance(s))

- Appears in 3 of 43 session folders
- Instances-per-folder for this type: {262: 1, 459: 1, 544: 1} (count : how many folders have that many)

**Sample: `05242_4/Illnessdegree_4_Leg_frontright_Acquisitiondata_04_09_2022_Acquisitiontime_11_49_07.csv`**

- Size: 1110.5 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.000986 -0.013770 -0.005542 -0.165869 -0.985639 0.031684 0.009391 -0.000540 0.000732 -1.759540 1.401115 -0.552757
0.010022 -0.004112 -0.013607 -0.004977 -0.165856 -0.985639 0.031750 0.008977 0.000122 -0.001461 -1.759940 1.401116 -0.552353
0.020073 -0.002887 -0.013382 -0.004349 -0.165829 -0.985642 0.031799 0.009398 0.001312 -0.002688 -1.760257 1.401134 -0.552035
0.030066 -0.005133 -0.014376 -0.004953 -0.165781 -0.985648 0.031862 0.007896 -0.001838 -0.000642 -1.760677 1.401169 -0.551625
0.040037 -0.003239 -0.013286 -0.006171 -0.165753 -0.985650 0.031932 0.009556 -0.000872 0.000590 -1.761114 1.401184 -0.551173
```

**Sample: `05242_4/Illnessdegree_4_Leg_frontright_Acquisitiondata_04_09_2022_Acquisitiontime_11_50_37.csv`**

- Size: 1112.2 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.007187 -0.009532 -0.003726 -0.105454 -0.994000 -0.029043 -0.012746 0.017581 -0.030918 -1.302052 1.461198 -1.206630
0.008491 -0.004387 -0.007531 -0.004955 -0.105202 -0.994022 -0.029197 -0.012403 0.012364 -0.029384 -1.300077 1.461399 -1.208455
0.018544 0.004215 -0.010220 -0.005270 -0.104969 -0.994043 -0.029331 -0.012867 0.007418 -0.033041 -1.298320 1.461589 -1.210126
0.028527 0.006401 -0.006469 -0.009157 -0.104744 -0.994063 -0.029466 -0.010871 0.005486 -0.029663 -1.296571 1.461771 -1.211818
0.038415 0.007792 -0.004299 -0.010253 -0.104533 -0.994081 -0.029606 -0.012646 0.005217 -0.025542 -1.294801 1.461937 -1.213532
```

**Sample: `05242_4/Illnessdegree_4_Leg_frontright_Acquisitiondata_04_09_2022_Acquisitiontime_11_52_07.csv`**

- Size: 1109.4 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.001701 -0.029747 -0.007291 -0.063500 -0.997973 0.004203 -0.005379 0.029181 -0.033806 -1.636896 1.507115 -0.862380
0.008873 -0.001008 -0.028191 -0.007469 -0.063186 -0.997994 0.004082 -0.007988 0.035807 -0.032736 -1.635315 1.507439 -0.863630
0.018776 -0.003318 -0.030404 -0.006257 -0.062844 -0.998016 0.003961 -0.005423 0.037848 -0.033390 -1.633734 1.507787 -0.864854
0.028619 -0.005873 -0.036448 -0.004221 -0.062502 -0.998037 0.003839 -0.005648 0.036595 -0.033335 -1.632150 1.508136 -0.866069
0.038552 -0.001365 -0.033640 -0.006274 -0.062158 -0.998059 0.003717 -0.004323 0.030131 -0.035713 -1.630532 1.508486 -0.867354
```

**Column-count consistency check across all 1265 instance(s) of this type:**
- Consistent: every instance has 13 columns.

### Type: `Illnessdegree_N_Leg_frontleft_Acquisitiondata_#_#_#_Acquisitiontime_#_#_#.csv`  (379 instance(s))

- Appears in 1 of 43 session folders
- Instances-per-folder for this type: {379: 1} (count : how many folders have that many)

**Sample: `05252_5/Illnessdegree_5_Leg_frontleft_Acquisitiondata_06_05_2022_Acquisitiontime_14_23_10.csv`**

- Size: 1102.5 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 0.003284 0.024597 -0.004084 -0.173328 -0.984853 -0.004669 -0.011041 0.024176 0.024373 -1.543868 1.396524 -2.325766
0.010254 0.000237 0.029197 -0.004341 -0.173485 -0.984825 -0.004782 -0.013390 0.031006 0.022118 -1.543236 1.396363 -2.326143
0.020256 0.006100 0.017620 0.001022 -0.173702 -0.984786 -0.004895 -0.014351 0.021657 0.026644 -1.542625 1.396139 -2.326505
0.030351 -0.006721 0.024416 -0.003897 -0.173989 -0.984735 -0.005022 -0.016225 0.019705 0.020805 -1.541939 1.395844 -2.327022
0.040115 0.014910 0.020617 -0.000420 -0.174166 -0.984703 -0.005144 -0.016470 0.009793 0.023168 -1.541268 1.395662 -2.327550
```

**Sample: `05252_5/Illnessdegree_5_Leg_frontleft_Acquisitiondata_06_05_2022_Acquisitiontime_14_27_42.csv`**

- Size: 1104.3 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.000537 0.010551 -0.000491 -0.093610 -0.995343 0.023003 0.004529 0.001164 -0.008381 -1.811759 1.474252 -1.977249
0.010302 -0.003286 0.011561 -0.003703 -0.093500 -0.995351 0.023107 0.003292 0.003467 -0.007442 -1.813073 1.474334 -1.975915
0.020287 -0.003502 0.015778 -0.005635 -0.093421 -0.995356 0.023192 0.004220 0.000697 -0.006095 -1.814133 1.474388 -1.974839
0.030295 -0.003912 0.018634 -0.003583 -0.093332 -0.995364 0.023236 0.000792 -0.003733 -0.004775 -1.814799 1.474466 -1.974185
0.040397 0.001467 0.018692 -0.003520 -0.093294 -0.995366 0.023285 -0.000872 -0.011451 -0.000934 -1.815387 1.474490 -1.973674
```

**Sample: `05252_5/Illnessdegree_5_Leg_frontleft_Acquisitiondata_06_05_2022_Acquisitiontime_14_29_12.csv`**

- Size: 1103.1 KB
- Encoding used to read: utf-8
- Detected delimiter: ' '
- Column count (whitespace-split header): 13
- Header: `['#Time(s)', 'Acceleration_x', 'Acceleration_z,', 'Acceleration_y', 'Gravity_x,', 'Gravity_y', 'Gravity_z', 'Rotation_x', 'Rotation_y', 'Rotation_z', 'Roll', 'Pitch', 'Yaw']`
- First rows:
```
#Time(s) Acceleration_x Acceleration_z, Acceleration_y Gravity_x, Gravity_y Gravity_z Rotation_x Rotation_y Rotation_z Roll Pitch Yaw
0.000000 -0.092202 -0.022073 -0.043513 -0.262199 -0.954671 -0.140906 0.112454 0.095410 0.078840 -1.077677 1.268553 -2.437481
0.010107 -0.036560 -0.021080 -0.010601 -0.262802 -0.954624 -0.140099 0.120480 0.101427 0.078110 -1.081025 1.268396 -2.432925
0.020164 0.003740 -0.016010 0.005990 -0.263459 -0.954567 -0.139248 0.117015 0.086364 0.091091 -1.084580 1.268205 -2.428193
0.030169 0.001004 0.003279 -0.013934 -0.264264 -0.954480 -0.138319 0.119407 0.071863 0.107592 -1.088595 1.267912 -2.423174
0.040214 -0.021771 0.006992 -0.040276 -0.265109 -0.954384 -0.137363 0.110986 0.054705 0.080098 -1.092744 1.267589 -2.418131
```

**Column-count consistency check across all 379 instance(s) of this type:**
- Consistent: every instance has 13 columns.

## Key questions this report should answer

- [ ] Is there one file per session, or multiple (e.g. per leg/sensor)? See 'Instances-per-folder for this type' above.
- [ ] If multiple files per session: do they share a common timestamp column that would allow merging them into one synchronized multi-channel window, or are they independent recordings?
- [ ] Is the Illnessdegree tag 0-indexed or 1-indexed, and is it present on every file?
- [ ] Do all files of the same type have the same column count/schema?
- [ ] Do any cows have inconsistent illness levels across sessions?