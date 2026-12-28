# OVD01 版本与复核记录

[分阶段命令及字段](README.md) · [测试输出](tests.txt) · [公开发布清单](PUBLIC_RELEASE_CHECKLIST.md)

## 执行历史

```text
7b67218123a6f79e68a2dbf58cc1ead1be722d23 FV02 base
579954be4f3e7d4655d8bcee277f904f0c373352 OVD01 preregister frozen online information, matched labels, pairing and case selection
95d9fb692a7035cc7e2ed95ba109ca53be33322e OVD01-A reproduce historical decisions, audit alias pairs and retain all 24 scores
5f15a276098d1c3edf7a098bf67cd731969f9441 OVD01-B isolate snapshot forecasts, match fixed and adaptive labels for every action
aac374d9695c6d07d3c6227a1a7dbf5241888f78 OVD01-C quantify phase conflicts and preserve eight matched physical replays
```

交付提交号可用 `git log -1 --format=%H -- OVD01_REPORT.md` 查询。所有提交在同一分支按上述顺序进行。

## 复核结果

- 旧 PA 与历史轨迹逐场景核对，CFL 容差为 1e-8 个百分点。动作等价检查使用 1e-10。五项自动测试通过。
- 首次汇总时，字段顺序检查中止。改为先核对字段集合再按指定顺序输出，未修改原始标签、在线记录或协议。
- 已按阶段运行完整诊断。另在独立目录运行 `python -m ovd01.reproduce --from-records`，复用 40 份标签与 40 份在线记录，重建其余 13 份数据和图表。93 份文件均一致，JSON 比解压内容，表格和图表统一换行符后比较。此轮复核没有重新生成上述 80 份记录。

## SHA256

下表为版本库中的文件字节，包括压缩文件本身。重新生成时压缩封装可能不同。

|路径|SHA256|
|---|---|
|`configs/OVD01.json`|`3b284c726a90ac02f386f6414a101a37929c4677b8a7fdc3e2305583eb58f583`|
|`ovd01/__init__.py`|`9bc60b094b7902c1442768bc305bb8c08ccfe463b29b1e373b22542f445dc66b`|
|`ovd01/analysis.py`|`656e487eb93210c1c0d3fc0ab5f93aa2427f7110406e516a35b722ba68253d42`|
|`ovd01/cases.py`|`664fc8bfba72b86e17338aeee87e2b4353ed0300e6f1ec0ee22866b5f59c2f34`|
|`ovd01/core.py`|`1eecb8273259a79c7caa2972f77af9f762b0b9f4cceb2575940341fb47c8f21f`|
|`ovd01/figures.py`|`9631613caede63c9d6ea6ef7504c2491ca93190074b558df1bb8852e20b45ac9`|
|`ovd01/labels.py`|`f0bcd8a5b65ff3069d68528e8e84bf4d76d42538a3fdc595c091bdb650bd3fe7`|
|`ovd01/online.py`|`0d93d8ee6d0f1539574be6384c8be1c2db82e2acce4094e5e08af11232b7c119`|
|`ovd01/reproduce.py`|`88cbfaf34ea71b1af1a6996592030695661ec4b2c39e356a6ad6f5a6face8d9c`|
|`ovd01/statistics.py`|`730409cd3c2a3815881fd697d298c996ecf3fb04dbbaf5e9d58656b75ce97d48`|
|`tests/test_ovd01.py`|`4b900497747aecbf31cce7bca38a7fd69564c8ef43198c76452ded7f697251b8`|
|`configs/FV02_registration.json`|`3ac205fb867f4e346848be5a61be3fa23fd3bc771b84cadf5664ca9f1ec9d68a`|
|`environment.py`|`4df3d8a425c8b71a6fd99adfa6bb590f968f75db60b50d29ce109b9eaf6ef8bb`|
|`learning.py`|`bafc484ddd967ed53cedc7642b65a97747f8c2a24aeed3b047d820cd36c1f68f`|
|`configs/protocol.json`|`83800cb88bea1bf6613e92be1ac3680a2979853840aae130e0425cf48a3d1630`|
|`mech01/dynamics.py`|`884dc3207167465413108aae77aeadf7791d23cee19789290da1cf22cdc65087`|
|`runs/FV01/PA-MAPPO/actors.pt`|`180e2ef1584f26eaf06e2a22b0e7b6f0712beabcb0c8af92dc82cd9035022523`|
|`baseline/R17_reward/PA_R17.pt`|`59e10e9b25dc9e6c59aa43d37ea92e31c54d0b8237c98172adec29c0ce6495c1`|
|`runs/MECH01/matched/cfl.csv`|`5f7ec3408525b4f3bac02405ef888b1cf0e6023ba586079bda2afd7bfa0ce0cb`|
|`runs/FV02/main/cfl.csv`|`7a0b8de3a810680b47c53a6e685e0319bc82ce97521b6f887b1f3aa5822a8c90`|
|`reports/OVD01/by_scene.csv`|`87fa6f421b3adb3ec8104d79dd65a31310dedb7abafd04d1256f12743fc3178d`|
|`reports/OVD01/case_traces.json.gz`|`62ea4b0239994ffdb70a143aa2001408973f0d095e3d2d0a073e133842b5211e`|
|`reports/OVD01/cases.csv`|`603fad37eb3ecf72074a7b2db5ede89a353684c56b5ab7aded67cd7150a4e70b`|
|`reports/OVD01/labels/9400004.json.gz`|`40f6c0e320dc2ee64fa695fc54311678ffe527d5f8e970a1b6b631c9564a3e38`|
|`reports/OVD01/labels/9400006.json.gz`|`5e9a0147aaa38744eb50003a85b8adda2721dd17dfa80359a0d6ede83dcb2a38`|
|`reports/OVD01/labels/9400008.json.gz`|`1bed9823372878ae492e6d149d913495f067ee95ebe5626ac2e43666818fa67d`|
|`reports/OVD01/labels/9400012.json.gz`|`56f1876601969f107d2b3f357239543260f1b4f807d19996f3e1a71c713e3728`|
|`reports/OVD01/labels/9400016.json.gz`|`0df43dff00a09f9412353514ee18c9abd958f40cd8f4c9e8869b6ce04fd6001d`|
|`reports/OVD01/labels/9400020.json.gz`|`eb909c1d46c886b8b7825db5b795f0169069a4d6f5fbfec424fa5d43dd05a6f9`|
|`reports/OVD01/labels/9400024.json.gz`|`ad18c453dd494b690197f92e97c8a20029e3dbc484bc08ec8f636378fdaeeac5`|
|`reports/OVD01/labels/9400026.json.gz`|`8cfcce1705655b397e60b5d97ef28453fe89f422f936bf699778eece2241db51`|
|`reports/OVD01/labels/9400028.json.gz`|`e6f1ef653d266bb2426b1a03cd36d7e3254f204ec5c40e63f15def29474eef4a`|
|`reports/OVD01/labels/9400030.json.gz`|`65a9f798ab47ecb7c872cc763f073016fed709124cbbbdfe5d7c17ae45c623f7`|
|`reports/OVD01/labels/9400032.json.gz`|`cd43010f991fa608b7d1bb07d041f431559540305bf066ddb660a4bbb665b978`|
|`reports/OVD01/labels/9400036.json.gz`|`0ccb94d398b32422e83a0e65bc39ff49f94458f71b3c32823c5c212cb17f03e6`|
|`reports/OVD01/labels/9400040.json.gz`|`66305b73620cfaa44452db478661ef5b81d5c80236b6c86dc61b107f662da30f`|
|`reports/OVD01/labels/9400043.json.gz`|`de987322dd1fb9c1559de79c30884338521e20788117cd20f11855036859a807`|
|`reports/OVD01/labels/9400044.json.gz`|`f4374eee8c5099224beca889451d36529ba52616d63e5ec4dd22d35730c7333b`|
|`reports/OVD01/labels/9400048.json.gz`|`785b61576ca8758260503860f7e18ef5d9f60aeed4186ff1d4a18d65e4dec91f`|
|`reports/OVD01/labels/9400052.json.gz`|`8f50e524348b03ddccf04f8ee1613ef7d508c17b3fa77389c13cf0baf66fd8dc`|
|`reports/OVD01/labels/9400054.json.gz`|`f019fc41a69801e76069d39d6c5046e9bda475ef11d9ed9342747407acffd423`|
|`reports/OVD01/labels/9400056.json.gz`|`182a317de0f0d0d548d335ee2137a658219a1ba6fd1252f11ace1a8e736eff4e`|
|`reports/OVD01/labels/9400058.json.gz`|`1d5195ce1fc290898c2414a8f5e4b4299847ecf37b6e6bb514c2bf49f6cc66ce`|
|`reports/OVD01/labels/9400060.json.gz`|`39c441bffb4b4f1f26209d739c1c62f035e836164cd7a056ef0e098625c80f2a`|
|`reports/OVD01/labels/9400061.json.gz`|`047f760a9aad8d6623508293af84bd9f4292b52a623c8f016110842af80cc65c`|
|`reports/OVD01/labels/9400065.json.gz`|`fcc580f1366446d97b406a514c5c653eb186419fa7f353b213946115610fa26e`|
|`reports/OVD01/labels/9400068.json.gz`|`3b92166f47173556fa3f41cd189240a3fb1e23b7a73255923a2d21d788a4bbed`|
|`reports/OVD01/labels/9400069.json.gz`|`7c2302ad4463824e8907b11a479e94c6a200219f79c224ac8d5cc35736bf263f`|
|`reports/OVD01/labels/9400070.json.gz`|`0ad9db69cf7932946f64706e6b59145a3162b8f66b5fe138ea54002d301a48b5`|
|`reports/OVD01/labels/9400072.json.gz`|`5a2b44bd980aafd95fa689b3d8754753c2743fed51350d896697dbfede16f8db`|
|`reports/OVD01/labels/9400075.json.gz`|`a21d1012d77343d6312ca3eb6b9e7ffb830d5cedf22b2ae0597022e2c065756d`|
|`reports/OVD01/labels/9400076.json.gz`|`77221a3fb5668ce7e3ca48bb951fcbf532339150d5bdbac4b3bf888f8b1dd7ce`|
|`reports/OVD01/labels/9400077.json.gz`|`7e3a1e95fed5cc8aa030ed6bd3ff068df44abbaed3b8fc854a9f2ed014d870a9`|
|`reports/OVD01/labels/9400078.json.gz`|`184f0d554e6a15c2149fb75ce4272e35f4d69c8d206d2e8bf3656651bd32c654`|
|`reports/OVD01/labels/9400080.json.gz`|`48b23d3f666a9cc4aa5847eed091e150916a596d881fd61382c1c0ae118a84f1`|
|`reports/OVD01/labels/9400082.json.gz`|`43b971944496318d534fb419e742641e2c08d2a51d16147a4045da51ed6fdc50`|
|`reports/OVD01/labels/9400084.json.gz`|`58979e183a201d33f0617c1b24e6f730dfe1cac242831053cd9d4555d6ae55f0`|
|`reports/OVD01/labels/9400086.json.gz`|`9dd4716a826751e4be9575841cf2cb892b6d5ebcf0f57ccf92d63440b4c69d34`|
|`reports/OVD01/labels/9400088.json.gz`|`7d350431ebfc4621085fb84f6dba21b4f5c755f9b96f38b2b551af0690f3b9fb`|
|`reports/OVD01/labels/9400092.json.gz`|`e9a5a42c548e3998ac7d535fc9b9b5f960f557896b44cbd2916509ec22a38347`|
|`reports/OVD01/labels/9400098.json.gz`|`2ca50a2cac9815c5fda8e43f84f9e97f83fcdfcdc62177225472f8902b8aa315`|
|`reports/OVD01/labels/9400099.json.gz`|`03fbb71e705f2f99fb65502c052c4a148cfb31423719dbc21bbeb9c84f75e9d0`|
|`reports/OVD01/labels/9400100.json.gz`|`399fa9d7e1ea0b039ecaae628eaba4d357af316ebcf5b887f1ed9660eface573`|
|`reports/OVD01/online/9400004.json.gz`|`9d8630bfa65d5b1b62024c1ebd455e2c2a27710f8393dcd647abeb38d90a6bb8`|
|`reports/OVD01/online/9400006.json.gz`|`cbd95ba595a20ad0bac7ea047ad190643586bdc5097f4535716950db347aada5`|
|`reports/OVD01/online/9400008.json.gz`|`50cc74d9ced459a640918c5f1499f809bdc51506b2be7476b6de4a81c5d71133`|
|`reports/OVD01/online/9400012.json.gz`|`cdae360d2375e2b565bd9fc9ad519e956410eb61d156c987bfcf04c31e7852de`|
|`reports/OVD01/online/9400016.json.gz`|`eeebf8bf6068fa774c121594c29ca9903ad8091fea945da7a7dff874ab8bd15f`|
|`reports/OVD01/online/9400020.json.gz`|`351067df81b524573165f46abd3cddcb8b5730160c73b303e11f25bd960fd727`|
|`reports/OVD01/online/9400024.json.gz`|`b419a316654d0d292569bb49d690a7fd1884e6e465e6a74c2282854bc0511bfb`|
|`reports/OVD01/online/9400026.json.gz`|`e1a0d8c523352c6449261996351833e58eddfa2b7e0e1ea31c9edc9af6dcdfa6`|
|`reports/OVD01/online/9400028.json.gz`|`a6e46a3a095f748cc4f2c1ad004cace5131f8db6b33fc9522d11d240c3d81199`|
|`reports/OVD01/online/9400030.json.gz`|`a529e3473054120e432aa9ea83d3046f0cc69309cfcffbf1a06ae76141de6d6a`|
|`reports/OVD01/online/9400032.json.gz`|`d413aea3f2b239b0ad51f57c8d58d8c593d1454429c60bf640f4025568b295af`|
|`reports/OVD01/online/9400036.json.gz`|`a939b06402b509e2ab804050b3d1676e6f5475c3b1b1f7af2172d6224c4758de`|
|`reports/OVD01/online/9400040.json.gz`|`8d7a6eb830a87cbbd308fda660dc3fd3276cef3c31ce4efe4f55def2c08b44b6`|
|`reports/OVD01/online/9400043.json.gz`|`4e4f2982a40015658671a2565bcf26ba375e06303b1eb0032468fb329bd604d0`|
|`reports/OVD01/online/9400044.json.gz`|`d60a325767f6d0d1b365ad98bffb88a8500085ffcbe27175762e182c880249c0`|
|`reports/OVD01/online/9400048.json.gz`|`5b2b4cbbd0769d4d68566ea2e8c92c084ba43929a2619e065faa1be41bf742e9`|
|`reports/OVD01/online/9400052.json.gz`|`92451d8ebd1aaa910dbbd02c4502299cb704dca6ec6ea210789d874466c83840`|
|`reports/OVD01/online/9400054.json.gz`|`7623223bf8a6828e55c9b0d8f51b316c82672d4e3efe9dbb12e5e3695a78f22d`|
|`reports/OVD01/online/9400056.json.gz`|`eca55eaf7914c1bf05cdf7f72eaa80f7284b613ac689c284231eae9bd5f37736`|
|`reports/OVD01/online/9400058.json.gz`|`48472c4ef9ab8a7d35d59806a7c17a0e002f798d8da79a214b9dddbd6d2ea896`|
|`reports/OVD01/online/9400060.json.gz`|`1eccf4148aef0ff2b8f65b65306c9051ecb1bfd4dc8cbb2263a15a59dec3aac3`|
|`reports/OVD01/online/9400061.json.gz`|`5b700b8db6bc4b2175d037b601c5a6f9ad7548fea4a33f2344754a36adf3c056`|
|`reports/OVD01/online/9400065.json.gz`|`ffb997d8280ec886995ea5322ae9c240cf74d7621f9113cb30cb1b4328bca3bb`|
|`reports/OVD01/online/9400068.json.gz`|`3fb23bbd4292fcd2e352ba910bb2e2574aa8312512b834487ecffae64fdac961`|
|`reports/OVD01/online/9400069.json.gz`|`6f5b7520004ebfa03f1c6234024ac29187b15b0ee4b4ea50756a43a38112310d`|
|`reports/OVD01/online/9400070.json.gz`|`0ab2d8b760965126dca62bd8b8916b453baaab463d014989ae81c792a6070a53`|
|`reports/OVD01/online/9400072.json.gz`|`1e62df3f8f37080c9dc926336e471f4372855611ba235f6b4f3ccad45b8601a4`|
|`reports/OVD01/online/9400075.json.gz`|`7c38c3d91ffba1176197524179b466c851802e19501e8620e35e62b70ce2e8f4`|
|`reports/OVD01/online/9400076.json.gz`|`d29f54d63c0a182304661cff54264bed7074c46669b36323a90267d9085f4c1f`|
|`reports/OVD01/online/9400077.json.gz`|`f5554f4547c0dd39688270ba6ec2cfd73897300de50eb1327206fdaf542050aa`|
|`reports/OVD01/online/9400078.json.gz`|`7e1a74f6cd568f73f9b9704f3f6cbd4e8e0a5cdb497e3cf38be0f97edc1e4d6d`|
|`reports/OVD01/online/9400080.json.gz`|`e935bedcd9c26b2213fa61871bb9fa83bf166893ddd3de5862902d666a42a933`|
|`reports/OVD01/online/9400082.json.gz`|`7443d36d5b9baaace562c28f8f292bd7086f6b5f28bb102c58d894c04f5e7ec5`|
|`reports/OVD01/online/9400084.json.gz`|`d1392000bf595b69bd4051053bed848b07dbe7b10c318294d89386b05007f1ad`|
|`reports/OVD01/online/9400086.json.gz`|`8e893a5ce600afc2520e80abd15b180ec03eba61872fd661c27f54f972a6143f`|
|`reports/OVD01/online/9400088.json.gz`|`eb0027f450deaf9a7798aab690b6ef708d8c793e9d2710c8d3d6b88eee23ad58`|
|`reports/OVD01/online/9400092.json.gz`|`06fd6e4187afedd9e413d6fb635ec9c21b67a5169711df63699b28ce4bccbe00`|
|`reports/OVD01/online/9400098.json.gz`|`ad44752c8bd3f12faf00f98e91c1bd9d30695e888d38680b79e384d3c4c92b5e`|
|`reports/OVD01/online/9400099.json.gz`|`ceb39cdc9c2fe4c494de5df80109fb6b6f55baf5c1901eb77cc7258407476ded`|
|`reports/OVD01/online/9400100.json.gz`|`66ee5a5380d02eb2a91c3aa7a3d0fa087c12fe3401d9d9ded5f9fb38b5f515a7`|
|`reports/OVD01/paired.csv`|`4afe22738d57d53b080218180eecdcf3a94df0706a3a3d72eae650bc7b333ed0`|
|`reports/OVD01/paired.svg`|`a1e0f9e3a46c3546b0c2f8d98c64d73cfb882e81c97cf4d7a8185ae2c2e1ba62`|
|`reports/OVD01/phase_summary.csv`|`f92cee5067588e3b056ccc595c8653b34f4dc578162ef168de219ad7d6f4bfd8`|
|`reports/OVD01/phases.svg`|`13cb099196191b01a4e994547687894b3dc72c05200972da86c78981b8211725`|
|`reports/OVD01/ranking.csv`|`9fdc519ad689903305645f478aff2ff90e900f606c5794b4f09be2875919561b`|
|`reports/OVD01/replay.csv`|`6b08a032e4b23c9130ca64ca6884fa936528e33d905824b76c2ed6d108c93f6a`|
|`reports/OVD01/state_actions.csv`|`dc27e425a0a7f01a6c8d85c4e369344bf2e32e4fa644c8520a23d754841f6599`|
|`reports/OVD01/state_scores.csv`|`a31f5c5604491ef6d287de4d7878619d4751a14036f1f777772120e9d9522244`|
|`reports/OVD01/state_summary.csv`|`44c923b814b00bac0de69e8be46cfb0991b28099fdb1844c00e50f55a50d06fc`|
|`reports/OVD01/states.json.gz`|`9fa0d84ce2ce853188bbe5bfda5dbfc03954b71ca401e42030502a6a65ae5e31`|
|`reports/OVD01/tests.txt`|`bcfa09d8935ea22b85642edfd755ced580c5f1dd54ef661b925733db19e7bef4`|
