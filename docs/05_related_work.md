# 05. Related work và đánh giá tính mới

Ngày kiểm tra: 2026-12-26. Phương pháp: tìm web, đọc abstract/snippet (KHÔNG đọc toàn văn bài nào trừ khi ghi rõ). Mọi thứ không xác minh được ghi **UNVERIFIED**. Không có nguồn nào được bịa; chỗ không tìm thấy nguồn được nói rõ.

Quy ước giả thuyết:
- **H1**: xác suất lock-in (cố định sớm vào arm dưới tối ưu) tăng theo alpha khi alpha hữu hạn và N hữu hạn.
- **H2**: B_eff là hàm của beta/alpha và bão hòa ở N.
- **H3**: phần "success" (phụ thuộc reward) của imitation đóng góp ~0 so với trung bình trung tính (neutral averaging).

Mức xác minh ghi cho từng nguồn: "abstract" = đã thấy abstract/mô tả từ trang chỉ mục; "snippet" = chỉ thấy tóm tắt của công cụ tìm kiếm; không nguồn nào đọc toàn văn.

---

## A. Nguồn trực tiếp của dự án

**1. Soma, K., Bouteiller, Y., Hamann, H., Beltrame, G. "The Hive Mind is a Single Reinforcement Learning Agent." arXiv:2410.17517 (v1 10/2024, v4 10/2025).** [abs](https://arxiv.org/abs/2410.17517) (mức: abstract)
- Tóm tắt: nhóm cá thể bắt chước hành vi thành công của nhau tương đương về toán học với một agent RL online; mô hình weighted voter của ong mật cho ra luật cập nhật "Maynard-Cross Learning".
- Liên hệ: là upstream. Khung của họ là giới hạn quần thể lớn/trung bình-trường (UNVERIFIED: chưa đọc toàn văn nên chưa biết họ có xử lý N hữu hạn hay alpha hữu hạn hay không). H1/H2 là câu hỏi về sai khác khỏi giới hạn đó; H3 hỏi liệu phần "success" của imitation có thật sự cần cho kết luận "single RL agent".

## B. Reinforcement learning kiểu Cross và replicator dynamics

**2. Börgers, T., Sarin, R. (1997). "Learning through reinforcement and replicator dynamics." Journal of Economic Theory 77(1), 1-14. DOI 10.1006/jeth.1997.2319.** [RePEc](https://econpapers.repec.org/RePEc:eee:jetheo:v:77:y:1997:i:1:p:1-14) (mức: abstract)
- Tóm tắt: Cross learning, trong giới hạn thời gian liên tục (learning rate nhỏ), hội tụ về replicator dynamics.
- H1: kết quả là trong giới hạn alpha -> 0 (xấp xỉ tất định). Với alpha hữu hạn quỹ đạo là ngẫu nhiên và có thể rơi vào biên; điều đó nhất quán với H1 nhưng bài này không phát biểu nó (UNVERIFIED: chưa đọc toàn văn).
- H2/H3: không trực tiếp (không có imitation giữa các agent).

**3. Börgers, T., Morales, A. J., Sarin, R. (2004). "Expedient and monotone learning rules." Econometrica 72(2), 383-405.** [RePEc](https://econpapers.repec.org/RePEc:ecm:emetrp:v:72:y:2004:i:2:p:383-405) (mức: abstract)
- Tóm tắt: đặc trưng hóa các luật học "absolutely expedient" và monotone; mỗi luật như vậy liên hệ với replicator dynamics; với 2 hành động có một luật trội.
- Liên hệ: cơ sở để so sánh Cross Learning với biến thể chuẩn hóa. Nguồn tìm được không nói gì trực tiếp về imitation (liên kết imitation nằm ở working paper của Morales, UNVERIFIED).

**4. Beggs, A. W. (2005). "On the convergence of reinforcement learning." Journal of Economic Theory 122(1), 1-36. DOI 10.1016/j.jet.2004.03.008.** [RePEc](https://econpapers.repec.org/RePEc:eee:jetheo:v:122:y:2005:i:1:p:1-36) (mức: abstract)
- Tóm tắt: dài hạn của luật Erev-Roth được điều khiển bởi phương trình liên quan tới replicator dynamics dạng Maynard Smith; loại bỏ chiến lược bị trội lặp.
- H1: cho thấy phân tích hội tụ cần stochastic approximation, và Maynard Smith (chuẩn hóa theo reward trung bình) khác replicator "thô". Liên quan trực tiếp tới ứng viên "Maynard-normalised Cross Learning". Phát biểu về alpha cố định: không có trong abstract.

**5. Hopkins, E., Posch, M. (2005). "Attainability of boundary points under reinforcement learning." Games and Economic Behavior 52(1) (DOI 10.1016/j.geb.2004.08.002; số tập/trang UNVERIFIED).** [bản working paper](https://core.ac.uk/download/28970624.pdf) (mức: working paper, đọc phần tóm tắt từ snippet)
- Tóm tắt: với mô hình Erev-Roth, học hội tụ với xác suất 0 tới các điểm bất ổn tuyến tính của replicator dạng điều chỉnh; xử lý điểm biên vì stochastic approximation chuẩn không áp dụng được ở biên.
- H1: liên quan nhất về mặt khái niệm. Lock-in = tiến tới điểm biên (đỉnh đơn hình) ở arm dưới tối ưu. Kết quả này nói về bước giảm dần, không phải alpha hằng, nên KHÔNG trực tiếp cho H1 (với alpha hằng mọi đỉnh đều là hấp thụ trong Cross Learning).

**6. Hopkins, E. (2002). "Two competing models of how people learn in games." Econometrica 70(6), 2141-2166.** [RePEc](https://econpapers.repec.org/RePEc:ecm:emetrp:v:70:y:2002:i:6:p:2141-2166) (mức: abstract)
- Tóm tắt: reinforcement learning với experimentation và stochastic fictitious play đều có chuyển động kỳ vọng là replicator bị nhiễu; khác biệt chính là tốc độ.
- Liên hệ: gián tiếp, ủng hộ ý "probability floor" (experimentation) như cơ chế chống lock-in. Không bàn H2/H3.

## C. Imitation và học xã hội trong kinh tế

**7. Schlag, K. H. (1998). "Why imitate, and if so, how? A boundedly rational approach to multi-armed bandits." Journal of Economic Theory 78(1), 130-156. DOI 10.1006/jeth.1997.2347.** [RePEc](https://econpapers.repec.org/RePEc:eee:jetheo:v:78:y:1998:i:1:p:130-156) (mức: abstract)
- Tóm tắt: luật imitation tối ưu trong lớp luật bộ nhớ hạn chế là sao chép hành động của cá thể quan sát được nếu kết quả của họ tốt hơn, với xác suất tỷ lệ với chênh lệch payoff ("proportional imitation"); khi cả quần thể dùng luật này thì xấp xỉ replicator.
- H3: RẤT liên quan. Đây là imitation phụ thuộc reward theo kiểu so sánh cặp, nằm ở nhóm cùng họ với Fermi. Nó cho thấy phần "success" là phần tạo ra động lực chọn lọc (drift về hướng arm tốt); H3 là phát biểu rằng trong cấu hình của dự án phần này nhỏ so với hiệu ứng trung bình hóa. Schlag không phát biểu H3 (UNVERIFIED: chưa đọc toàn văn).
- Cũng là cơ sở trực tiếp cho ứng viên "Fermi-rule imitation".

**8. Analytis, P. P., Stojic, H., Gelastopoulos, A., Moussaïd, M. "Diversity of preferences can increase collective welfare in sequential exploration problems." arXiv:1703.10970 (Collective Intelligence conf., 2017).** [arXiv](https://arxiv.org/abs/1703.10970) (mức: abstract)
- LƯU Ý: bài này KHÔNG phải về "imitation vs individual learning" như tên gợi ý trong yêu cầu; nó nói về việc sao chép lựa chọn của người đi trước trong bài toán khám phá tuần tự và lợi ích của đa dạng sở thích. Chỉ liên quan lỏng (copying làm mất thông tin của nhóm). Nên không dùng làm trụ cột. Nếu ID arXiv trong kế hoạch được ghi nhầm, cần tìm lại nguồn đúng; tôi không tìm được bài kinh tế nào khớp chính xác ý "imitation vs individual learning" qua arXiv ID.
- Nguồn thay thế gần ý hơn có thật (mức: snippet): Jost & Li (2013), Theory in Biosciences, "Imitation vs individual learning" kiểu quần thể hỗn hợp; trích dẫn đầy đủ UNVERIFIED (chỉ thấy tên tác giả và năm qua [Springer](https://link.springer.com/article/10.1007/s12064-013-0175-6)).

## D. Bandit đa agent / học xã hội

**9. Martínez-Rubio, D., Kanade, V., Rebeschini, P. (2019). "Decentralized cooperative stochastic bandits." NeurIPS 2019; arXiv:1810.04468.** [arXiv](https://arxiv.org/pdf/1810.04468v2.pdf) (mức: snippet; tên đầy đủ của tác giả/tựa UNVERIFIED, chỉ thấy tên Martínez-Rubio và Kanade trong snippet)
- Tóm tắt: các agent trao đổi qua đồ thị dùng consensus gia tốc để ước lượng reward trung bình mỗi arm, rồi chạy UCB trên ước lượng đó; regret khớp với tập trung cộng một số hạng phụ thuộc spectral gap.
- H2: đồng dạng về trực giác: trung bình hóa qua mạng cho hiệu quả như tăng lượng mẫu, giới hạn bởi tổng số agent và độ liên thông. Khác ở chỗ họ chia sẻ ước lượng giá trị (không phải policy), và dùng UCB (không phải Cross Learning), nhiều mẫu nhưng không có dynamic tuyến tính.

**10. Chawla, R., Sankararaman, A., Ganesh, A., Shakkottai, S. (2020). "The Gossiping Insert-Eliminate algorithm for multi-agent bandits." AISTATS 2020; arXiv:2001.05452.** [arXiv](https://arxiv.org/abs/2001.05452v2) (mức: snippet; tác giả/venue UNVERIFIED vì chỉ thấy tiêu đề trong kết quả tìm kiếm, tôi thấy nó nêu "N agents ... regret nhỏ hơn hệ số ~N")
- Tóm tắt: gossip theo cặp, regret mỗi agent giảm hệ số cỡ N so với không hợp tác.
- H2: ủng hộ ý "bão hòa ở N" như giới hạn lý thuyết của lợi ích hợp tác (lợi tối đa là N lần). Thuật toán khác hoàn toàn (elimination).

Ghi chú: tôi KHÔNG tìm thấy nguồn nào về bandit đa agent mà imitation policy kiểu voter/Cross Learning được phân tích như giảm phương sai ở alpha hữu hạn. Đó là khoảng trống tôi không lấp được bằng tìm kiếm (có thể tồn tại; UNVERIFIED).

## E. Batch size hiệu dụng, noise scale, linear scaling

**11. McCandlish, S., Kaplan, J., Amodei, D., OpenAI Dota Team (2018). "An Empirical Model of Large-Batch Training." arXiv:1812.06162.** [arXiv](https://arxiv.org/abs/1812.06162) (mức: abstract + trang blog OpenAI)
- Tóm tắt: gradient noise scale B_noise = E|G - G_true|^2 / |G_true|^2 dự đoán batch size tới hạn (B_crit ~ B_noise) trên nhiều miền gồm RL.
- H2: nguồn trực tiếp nhất cho ngôn ngữ "effective batch size / critical batch size". Hàm ý: B_eff nên được định nghĩa qua phương sai (noise), không qua số agent thuần túy, và có B_crit/bão hòa. Điều này khiến H2 là một ứng dụng của khung đã biết, không phải khái niệm mới.

**12. Smith, S. L., Le, Q. V. (2018). "A Bayesian perspective on generalization and stochastic gradient descent." ICLR 2018; arXiv:1710.06451.** [arXiv](https://arxiv.org/abs/1710.06451v3) (mức: abstract)
- Tóm tắt: coi SGD là SDE, noise scale g ~ epsilon*N/B (learning rate x kích thước tập / batch); batch tối ưu tỷ lệ với learning rate.
- H1/H2: là mẫu chuẩn của "tỷ lệ alpha/B như thang nhiễu". Ánh xạ: alpha/B_eff đóng vai g. Lock-in tăng theo alpha (H1) tương đương noise scale tăng; B_eff tăng (nhờ beta) giảm nó.

**13. Smith, S. L., Kindermans, P.-J., Ying, C., Le, Q. V. (2018). "Don't decay the learning rate, increase the batch size." ICLR 2018; arXiv:1711.00489.** [arXiv](https://arxiv.org/abs/1711.00489?context=cs) (mức: abstract)
- Tóm tắt: giảm learning rate hệ số alpha tương đương tăng batch hệ số alpha về noise scale.
- Liên hệ: trực tiếp tới ứng viên "coupling annealing" (tăng coupling/B_eff theo thời gian tương tự giảm alpha) và tới mối quan hệ lr/batch trong H2.

**14. Goyal, P., et al. (2017). "Accurate, large minibatch SGD: training ImageNet in 1 hour." arXiv:1706.02677.** [arXiv](https://arxiv.org/abs/1706.02677) (mức: abstract)
- Tóm tắt: linear scaling rule (nhân batch với k thì nhân learning rate với k) kèm warmup.
- H2: dạng hàm "chỉ phụ thuộc alpha/B" là chính linear scaling rule; H2 dự đoán một quy luật tương tự cho beta/alpha.

**15. Stich, S. U. (2019). "Local SGD converges fast and communicates little." ICLR 2019; arXiv:1805.09767.** [arXiv](https://arxiv.org/abs/1805.09767) (mức: abstract)
- Tóm tắt: các worker chạy SGD độc lập và chỉ thỉnh thoảng lấy trung bình; tăng tốc tuyến tính theo số worker (lồi).
- H2: tương tự "N agent chạy độc lập, trung bình hóa thưa" (coupling ~ tần suất trung bình hóa). Là nguồn cho ý "trung bình hóa quần thể = giảm phương sai tỷ lệ 1/N". Federated averaging/population-based training cụ thể (McMahan et al., Jaderberg et al.): TÔI KHÔNG tìm kiếm nên UNVERIFIED, không trích.

## F. Quần thể hữu hạn, fixation, drift

**16. Kimura, M. (1962). "On the probability of fixation of mutant genes in a population." Genetics 47(6), 713-719. DOI 10.1093/genetics/47.6.713.** [PDF](https://www.zoology.ubc.ca/~mmosmond/let/pdfs/Kimura_1962.pdf) (mức: abstract/snippet)
- Tóm tắt: xác suất fixation phụ thuộc tần số đầu và trung bình/phương sai của thay đổi tần số mỗi thế hệ (xấp xỉ khuếch tán).
- H1/H2: cốt lõi. Fixation do drift tỷ lệ với phương sai/trung bình = tỷ số "diffusion/drift". Với alpha hằng, phương sai bước ~ alpha^2 trong khi drift ~ alpha, nên tỷ số ~ alpha, và đó chính là tham số tương đương 1/(N_e s) hoặc 1/(4 N_e s) của Kimura. H1 và H2 gần như là phép ánh xạ này (xem phần dưới).

**17. Charlesworth, B. (2009). "Fundamental concepts in genetics: effective population size and patterns of molecular evolution and variation." Nature Reviews Genetics 10(3), 195-205. DOI 10.1038/nrg2526.** [Nature](https://www.nature.com/articles/nrg2526) (mức: snippet)
- Tóm tắt: N_e chi phối độ mạnh của drift; N_e có nhiều định nghĩa (variance effective size, v.v.).
- H2: "B_eff" tương đương "variance effective size" N_e. Có thể mượn nguyên khái niệm và định nghĩa theo phương sai.

**18. Nowak, M. A., Sasaki, A., Taylor, C., Fudenberg, D. (2004). "Emergence of cooperation and evolutionary stability in finite populations." Nature 428, 646-650. DOI 10.1038/nature02414.** [DOI](https://www.doi.org/10.1038/NATURE02414) (mức: snippet)
- Tóm tắt: quá trình Moran với fitness phụ thuộc tần số, điều kiện ổn định tiến hóa ở quần thể hữu hạn.
- Liên hệ: khung xác suất fixation trong quần thể hữu hạn; nền cho H1 ở N hữu hạn.

**19. Traulsen, A., Claussen, J. C., Hauert, C. (2005). "Coevolutionary dynamics: from finite to infinite populations." Physical Review Letters 95, 238701. arXiv:cond-mat/0409655.** [arXiv](https://arxiv.org/abs/cond-mat/0409655v3) (mức: abstract)
- Tóm tắt: các quá trình vi mô khác nhau cho ra replicator chuẩn hoặc điều chỉnh (Maynard Smith); động lực quần thể hữu hạn có thể khác định tính so với giới hạn vô hạn.
- H1/H2 và ứng viên "Maynard-normalised": cho thấy chuẩn hóa theo reward trung bình = chọn quá trình vi mô, không chỉ là kỹ thuật. Ủng hộ lập luận rằng "single RL agent" chỉ đúng ở giới hạn.

**20. Traulsen, A., Nowak, M. A., Pacheco, J. M. (2006). "Stochastic dynamics of invasion and fixation." Physical Review E 74, 011909 (arXiv:q-bio/0609020), và Traulsen, A., Pacheco, J. M., Nowak, M. A. (2007). "Pairwise comparison and selection temperature in evolutionary game dynamics." J. Theor. Biol. 246, 522-529.** [arXiv](https://arxiv.org/abs/q-bio/0609020), [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2001316) (mức: abstract; danh sách tác giả bài PRE 2006 là UNVERIFIED về thứ tự)
- Tóm tắt: luật so sánh cặp với hàm Fermi, tham số beta là cường độ chọn lọc; beta nhỏ = gần trung tính (drift), beta lớn = imitation cực đoan; bất biến khi cộng hằng vào payoff.
- H3: rất trực tiếp. Fermi cho phép chỉnh liên tục từ "trung tính" (beta_F -> 0) tới "mạnh". H3 tương đương: ở cấu hình hiện tại phần imitation hoạt động ở chế độ trung tính. Dùng EMA value là cách biến payoff ngẫu nhiên thành tín hiệu bớt nhiễu hơn reward nhị phân.

**21. Maynard Smith, J. (1982). "Evolution and the Theory of Games." Cambridge University Press.** (mức: UNVERIFIED, tôi không tìm kiếm nguồn này; chỉ trích như sách kinh điển mà các bài 4, 19 nhắc tới "Maynard Smith version of replicator"). Dùng cho "chuẩn hóa theo fitness trung bình". Không dựa vào nó cho phát biểu cụ thể nào.

---

## G. Đánh giá tính mới (trung thực)

### H1: lock-in tăng theo alpha (hữu hạn)
- **Gần như đã biết / suy ra từ kết quả đã biết.** Nền tảng: Börgers-Sarin chỉ cho replicator ở alpha -> 0; với alpha hữu hạn Cross Learning là chuỗi Markov có đỉnh đơn hình hấp thụ, nên fixation hầu như chắc chắn xảy ra (chuỗi hữu hạn hấp thụ). Câu hỏi là xác suất rơi vào arm SAI, và khung khuếch tán Kimura cho đúng loại kết quả này (xác suất fixation sai ~ hàm của diffusion/drift ~ alpha). Kết luận định tính "alpha lớn hơn -> nhiễu hơn -> fixation sai nhiều hơn" gần như hiển nhiên về mặt lý thuyết.
- **Có thể mới ở mức cụ thể**: định lượng thực nghiệm cho Cross Learning trên bandit 10 arm (đường cong lock-in theo alpha, có hay không ngưỡng). Chưa tìm thấy nguồn đo đúng thứ này (UNVERIFIED: chưa tìm kỹ, tôi chỉ chạy một số truy vấn).
- Lưu ý: Hopkins-Posch xử lý bước giảm dần; phân tích alpha hằng là tình huống khác. Đừng viện dẫn như thể đã chứng minh H1.

### H2: B_eff = f(beta/alpha), bão hòa ở N
- **Khung đã biết**: noise scale = lr/batch (Smith & Le; Goyal et al.; McCandlish et al.) và N_e variance-effective size (Kimura, Charlesworth). Ý "trung bình hóa qua mạng giảm phương sai, lợi tối đa cỡ N" cũng đã có (Stich; Chawla et al.; Martínez-Rubio et al.). Việc B_eff chỉ phụ thuộc tỷ số beta/alpha là một phép phân tích thứ nguyên rất tự nhiên (hai tốc độ cạnh tranh: alpha đẩy phân kỳ do chọn lọc/nhiễu, beta kéo hội tụ), tương tự tỷ số drift/diffusion. Cũng giống mô hình Moran với "migration/mixing" làm giảm phân hóa giữa các deme: quan hệ giữa tốc độ trộn và N_e trong quần thể có cấu trúc đã có trong di truyền quần thể (UNVERIFIED: chưa tìm nguồn cụ thể, chỉ nhớ chung, không trích).
- **Có thể mới**: (i) áp dụng cho Cross Learning + imitation có xác suất bằng reward; (ii) đo B_eff thực nghiệm và chỉ ra hình dạng hàm f cùng điểm bão hòa; (iii) nối với claim "Hive Mind = single RL agent": single agent với batch N chỉ đúng khi beta/alpha đủ lớn. Chưa thấy nguồn nào làm đúng điều này (UNVERIFIED).
- Rủi ro: nếu B_eff chỉ được định nghĩa bằng cách khớp với kết quả mô phỏng thì dễ thành vòng tròn; nên định nghĩa độc lập (qua phương sai của trung bình quần thể hoặc qua thời gian trộn).

### H3: phần "success" đóng góp ~0
- **Không thấy nguồn nào phát biểu đúng như vậy cho cấu hình này.** Schlag (1998) và họ Fermi (Traulsen) cho thấy phần phụ thuộc payoff chính là cơ chế tạo chọn lọc; việc nó nhỏ so với trung bình hóa trung tính là kết quả thực nghiệm/định lượng cụ thể, không phải kết quả đã biết. Hợp lý về trực giác (xác suất sao chép = reward với reward trong [0,1] chỉ điều biến tốc độ, và với Bernoulli reward gần nhau giữa các arm thì chênh lệch tín hiệu nhỏ) nhưng đó là suy luận, không phải nguồn.
- **Đây là phần có khả năng mới nhất, đồng thời dễ sai nhất**: kết quả "~0" phụ thuộc vào khoảng cách giữa các arm, N, beta; cần ablation (so với neutral averaging thuần, cùng beta hiệu dụng) và báo cáo khoảng tin cậy. Cần cẩn thận vì "xác suất = reward của partner" làm tốc độ trung bình hóa phụ thuộc reward trung bình (một hiệu ứng thời gian), phải kiểm soát để không nhầm với tín hiệu chọn lọc.

### Cách diễn đạt an toàn (gợi ý)
- Nên: "Chúng tôi đo bằng thực nghiệm mức giảm phương sai do coupling, biểu diễn bằng một batch size hiệu dụng B_eff theo cách tương tự gradient noise scale (McCandlish et al., 2018) và variance effective population size (Kimura, 1962; Charlesworth, 2009)."
- Nên: "Trong thiết lập của chúng tôi, thành phần imitation phụ thuộc reward không có đóng góp phân biệt được thống kê so với trung bình hóa trung tính" (kèm điều kiện: tham số, khoảng tin cậy, số seed).
- Nên: "Kết quả nhất quán với kỳ vọng từ lý thuyết khuếch tán, theo đó rủi ro fixation sai tăng cùng tỷ số diffusion/drift."
- Tránh: "chúng tôi phát hiện alpha lớn gây lock-in" như phát hiện mới; "chúng tôi chứng minh B_eff = ..." nếu chỉ có mô phỏng; "imitation không giúp chọn arm tốt" tổng quát hóa (chỉ nói trong dải tham số đã thử); "lần đầu tiên" khi chưa có khảo sát tài liệu đầy đủ.
- Tránh nêu bài 1703.10970 như bằng chứng về imitation vs individual learning (xem mục C.8).

### Khoảng trống của lần kiểm tra này
- Chưa đọc toàn văn bài nào; chưa tìm: population-based training (Jaderberg et al. 2017), federated averaging (McMahan et al. 2017), Benaïm-Weibull (2003), Ianni, Roth-Erev gốc, Moran 1962, Wright-Fisher/Ewens. Tất cả UNVERIFIED nếu muốn trích.
- Chưa tìm được bài phân tích Cross Learning ở alpha hằng bằng khuếch tán/phương sai quần thể (có thể có).
- Cần đọc toàn văn Hive Mind (mục 1) để biết họ đã nói gì về N hữu hạn và về vai trò của thành phần reward trước khi khẳng định tính mới của H1-H3.
