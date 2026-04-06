# Audit Sitasi Bab 1-4

## Ringkasan Eksekutif
- Ruang lingkup: Bab 1-4 pada docs/DRAFT
- Total kalimat/kemunculan sitasi terdeteksi: 60
- Total key sitasi unik di Bab 1-4: 38
- Ghost citation A (key di teks tidak ada di .bib): 0
- Ghost citation B (entri .bib tidak terpakai pada Bab 1-4): 123
- Duplicate key persis: 0
- Semantic duplicate high-confidence: 3
- URL/DOI mati (global): 12
- URL/DOI restricted (global): 44
- URL/DOI unverifiable (global): 5

## Ghost Citation A
- Tidak ada

## Duplikasi High-Confidence
- liu2025vehicle, liu2025vehicleflow :: same DOI 10.3390/wevj16010013
- zhang2022bytetrack_eccv, zhang2022bytetrack_full :: same DOI 10.1007/978-3-031-20047-2_1
- kimball2013dwtoolkit, kimball2013toolkit :: same normalized title+year+first-author

## Konflik Metadata DOI
- dendorfer2021motchallenge dan luiten2021hota memakai DOI yang sama di file saat ini.
- Verifikasi CrossRef menunjukkan DOI 10.1007/s11263-020-01375-2 adalah milik HOTA (luiten2021hota).
- DOI untuk MOTChallenge adalah 10.1007/s11263-020-01393-0, sehingga kasus ini bukan duplikasi merge, melainkan koreksi metadata.

## Status URL/DOI pada Key yang Dipakai di Bab 1-4
- dead: aboah2023helmet, bhatt2024grafana, feick2018fundamentals, labelyourdata2024metrics, rektoritrea2017disiplin
- restricted: Polin2023SmartCampus, alghamdi2023vehicle, amin2022traffic, doriausta2025intelligent, false_positive_2013, kreps2014questioning, liu2025vehicle, rachmadian2024kesadaran, zaharia2016apachespark, zheng2023improved
- unverifiable: patel2025streaming

## Tabel Evidence Kecocokan Sitasi
| No | Lokasi Klaim | Kalimat (Cuplikan) | Key Sitasi | Ada di .bib | Status URL/DOI | Status Korelasi | Evidence Ringkas |
|----|--------------|--------------------|------------|-------------|----------------|-----------------|------------------|
| 1 | docs/DRAFT/1-pendahuluan.tex:10 | berwawasan lingkungan \cite{itera2019renstra}. Salah satu implementasinya | itera2019renstra | ya | reachable | terpetakan-bibliografis | Judul sumber: Draf Rencana Strategis (Renstra) Institut Teknologi Sumatera Tahun 2019-2024 |
| 2 | docs/DRAFT/1-pendahuluan.tex:17 | \cite{Polin2023SmartCampus}. Kombinasi nilai ekologis dan teknologi tersebut | Polin2023SmartCampus | ya | restricted | terpetakan-bibliografis | Judul sumber: The Making of Smart Campus: A Review and Conceptual Framework |
| 3 | docs/DRAFT/1-pendahuluan.tex:25 | \cite{itera2025dashboard}. Pertumbuhan ini berkorelasi dengan meningkatnya | itera2025dashboard | ya | reachable | terpetakan-bibliografis | Judul sumber: Dashboard Mahasiswa - Data Akademik dan Statistik Mahasiswa |
| 4 | docs/DRAFT/1-pendahuluan.tex:27 | \cite{purwanti2018analisisitenas}. Berbagai studi menunjukkan bahwa kenaikan | purwanti2018analisisitenas | ya | reachable | terpetakan-bibliografis | Judul sumber: Analisis Pemilihan Moda Transportasi di Kampus Itenas |
| 5 | docs/DRAFT/1-pendahuluan.tex:30 | \cite{rachmadian2024kesadaran}. Itera telah memulai pengembangan transportasi | rachmadian2024kesadaran | ya | restricted | terpetakan-bibliografis | Judul sumber: Membentuk Kesadaran dan Keterlibatan Mahasiswa sebagai Aktor Penggunaan Transportasi dan Energi Berkelanjutan di Perguru |
| 6 | docs/DRAFT/1-pendahuluan.tex:31 | umum melalui Smart BRT \cite{antaranews2025brt}, tetapi kapasitas dan | antaranews2025brt | ya | reachable | terpetakan-bibliografis | Judul sumber: Itera kembangkan layanan transportasi umum Smart {BRT} untuk warga |
| 7 | docs/DRAFT/1-pendahuluan.tex:36 | \cite{safitri2020gambaran}. Penelitian lain mengidentifikasi beberapa penyebab | safitri2020gambaran | ya | reachable | terpetakan-bibliografis | Judul sumber: Gambaran Tingkat Kepatuhan Penggunaan Helm Saat Berangkat ke Kampus dan Faktor-Faktor yang Mempengaruhinya pada Mahasisw |
| 8 | docs/DRAFT/1-pendahuluan.tex:39 | \cite{nobrihas2023kepatuhan}. Untuk menekan risiko kecelakaan, Itera telah menetapkan kebijakan resmi | nobrihas2023kepatuhan | ya | reachable | terpetakan-bibliografis | Judul sumber: Kepatuhan Penggunaan Helm Saat Berkendara Dalam Mencegah Cedera Kepala Pada Pengendara Remaja |
| 9 | docs/DRAFT/1-pendahuluan.tex:43 | \cite{rektoritrea2017disiplin}. Namun, tantangan utama masih berada pada | rektoritrea2017disiplin | ya | dead | terpetakan-bibliografis | Judul sumber: Peraturan Rektor Institut Teknologi Sumatera Nomor 1 Tahun 2017 tentang Disiplin Mahasiswa |
| 10 | docs/DRAFT/1-pendahuluan.tex:62 | \cite{liu2025vehicle}. Berbeda dengan pendekatan yang berhenti pada tahap identifikasi visual, | liu2025vehicle | ya | restricted | terpetakan-bibliografis | Judul sumber: Vehicle Flow Detection and Tracking Based on an Improved YOLOv8n and ByteTrack Framework |
| 11 | docs/DRAFT/2-tinjauan-pustaka.tex:38 | \textbf{Figo Agil Alunjati \cite{alunjati2025intersection}} \newline | alunjati2025intersection | ya | reachable | terpetakan-bibliografis | Judul sumber: Architecture of Four-Arm Intersection Performance Evaluation System Based on Turn Movement Count and Omnidirectional Cam |
| 12 | docs/DRAFT/2-tinjauan-pustaka.tex:44 | \textbf{Liu et al. \cite{liu2025vehicle}} \newline | liu2025vehicle | ya | restricted | terpetakan-bibliografis | Judul sumber: Vehicle Flow Detection and Tracking Based on an Improved YOLOv8n and ByteTrack Framework |
| 13 | docs/DRAFT/2-tinjauan-pustaka.tex:50 | \textbf{Aboah et al. \cite{aboah2023helmet}} \newline | aboah2023helmet | ya | dead | terpetakan-bibliografis | Judul sumber: Real-Time Multi-Class Helmet Violation Detection Using Few-Shot Data Sampling Technique and YOLOv8 |
| 14 | docs/DRAFT/2-tinjauan-pustaka.tex:56 | \textbf{Do et al. \cite{do2025ramots}} \newline | do2025ramots | ya | reachable | terpetakan-bibliografis | Judul sumber: RAMOTS: A Real-Time System for Aerial Multi-Object Tracking Based on Deep Learning and Big Data Technology |
| 15 | docs/DRAFT/2-tinjauan-pustaka.tex:68 | \textit{Big Data} merupakan kumpulan data berukuran besar, tumbuh cepat, dan beragam, sehingga tidak lagi efisien jika diolah dengan pendekatan tradisional. Karakteristik utama \textit{Big Data} dikenal sebagai "5V" \cit... | marz2015big | ya | reachable | terpetakan-bibliografis | Judul sumber: Big Data: Principles and Best Practices of Scalable Real-Time Data Systems |
| 16 | docs/DRAFT/2-tinjauan-pustaka.tex:87 | Penelitian ini menghadapi tantangan pada aspek \textit{volume} dan \textit{velocity}, sehingga mendorong penggunaan \textit{stream processing} dibandingkan \textit{batch processing}. Salah satu pendekatan yang relevan ad... | marz2015big | ya | reachable | terpetakan-bibliografis | Judul sumber: Big Data: Principles and Best Practices of Scalable Real-Time Data Systems |
| 17 | docs/DRAFT/2-tinjauan-pustaka.tex:91 | Arsitektur Kappa adalah pendekatan pemrosesan \textit{Big Data} yang berfokus pada aliran data \textit{real-time} \cite{kreps2014iheartlogs}. Pendekatan ini menyederhanakan Arsitektur Lambda dengan menghilangkan pemisaha... | kreps2014iheartlogs | ya | reachable | terpetakan-bibliografis | Judul sumber: I Heart Logs: Event Data, Stream Processing, and Data Integration |
| 18 | docs/DRAFT/2-tinjauan-pustaka.tex:91 | Arsitektur Kappa adalah pendekatan pemrosesan \textit{Big Data} yang berfokus pada aliran data \textit{real-time} \cite{kreps2014iheartlogs}. Pendekatan ini menyederhanakan Arsitektur Lambda dengan menghilangkan pemisaha... | kreps2014iheartlogs | ya | reachable | terpetakan-bibliografis | Judul sumber: I Heart Logs: Event Data, Stream Processing, and Data Integration |
| 19 | docs/DRAFT/2-tinjauan-pustaka.tex:91 | Arsitektur Kappa adalah pendekatan pemrosesan \textit{Big Data} yang berfokus pada aliran data \textit{real-time} \cite{kreps2014iheartlogs}. Pendekatan ini menyederhanakan Arsitektur Lambda dengan menghilangkan pemisaha... | feick2018fundamentals | ya | dead | terpetakan-bibliografis | Judul sumber: Fundamentals of Stream Processing |
| 20 | docs/DRAFT/2-tinjauan-pustaka.tex:105 | \caption{Alur Data Arsitektur Kappa \cite{kappaarchitecture2020}} | kappaarchitecture2020 | ya | reachable | terpetakan-bibliografis | Judul sumber: Streaming information integration unit for mass customization |
| 21 | docs/DRAFT/2-tinjauan-pustaka.tex:115 | \textit{microservices} \cite{kreps2014questioning}. Penerapan Kafka pada | kreps2014questioning | ya | restricted | terpetakan-bibliografis | Judul sumber: Questioning the Lambda Architecture |
| 22 | docs/DRAFT/2-tinjauan-pustaka.tex:117 | \cite{ayae2017video}, yang menunjukkan bahwa Kafka mampu menjaga kontinuitas | ayae2017video | ya | reachable | terpetakan-bibliografis | Judul sumber: A Video Analysis Framework using Apache Kafka and Apache Spark Streaming |
| 23 | docs/DRAFT/2-tinjauan-pustaka.tex:132 | mengolah aliran data yang sama secara independen \cite{kreps2014questioning}. | kreps2014questioning | ya | restricted | terpetakan-bibliografis | Judul sumber: Questioning the Lambda Architecture |
| 24 | docs/DRAFT/2-tinjauan-pustaka.tex:136 | \cite{ayae2017video}. | ayae2017video | ya | reachable | terpetakan-bibliografis | Judul sumber: A Video Analysis Framework using Apache Kafka and Apache Spark Streaming |
| 25 | docs/DRAFT/2-tinjauan-pustaka.tex:141 | \caption{Arsitektur komponen inti Apache Kafka \cite{ayae2017video}} | ayae2017video | ya | reachable | terpetakan-bibliografis | Judul sumber: A Video Analysis Framework using Apache Kafka and Apache Spark Streaming |
| 26 | docs/DRAFT/2-tinjauan-pustaka.tex:148 | \cite{zaharia2016apachespark}. Untuk kebutuhan \textit{real-time}, Spark | zaharia2016apachespark | ya | restricted | terpetakan-bibliografis | Judul sumber: Apache Spark: a unified engine for big data processing |
| 27 | docs/DRAFT/2-tinjauan-pustaka.tex:151 | \cite{zaharia2018structured}. Pendekatan ini mendukung konsistensi hasil, | zaharia2018structured | ya | reachable | terpetakan-bibliografis | Judul sumber: Structured Streaming: A Declarative API for Real-Time Applications in Apache Spark |
| 28 | docs/DRAFT/2-tinjauan-pustaka.tex:194 | (\textit{single-stage detector}) \cite{redmon2016you}. Berbeda dengan metode | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 29 | docs/DRAFT/2-tinjauan-pustaka.tex:197 | \cite{redmon2016you}. | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 30 | docs/DRAFT/2-tinjauan-pustaka.tex:211 | \caption{Ilustrasi mekanisme prediksi \textit{bounding box} pada YOLO \cite{redmon2016you}} | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 31 | docs/DRAFT/2-tinjauan-pustaka.tex:225 | \textit{confidence}, dan klasifikasi \cite{redmon2016you}. Parameter | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 32 | docs/DRAFT/2-tinjauan-pustaka.tex:237 | \textit{fully connected} \cite{redmon2016you}. Lapisan konvolusional | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 33 | docs/DRAFT/2-tinjauan-pustaka.tex:245 | \caption{Arsitektur YOLO sebagai \textit{single-stage object detector}\cite{redmon2016you}.} | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 34 | docs/DRAFT/2-tinjauan-pustaka.tex:305 | \cite{zhang2022bytetrack_eccv}, yang menerapkan asosiasi dua tahap untuk | zhang2022bytetrack_eccv | ya | reachable | terpetakan-bibliografis | Judul sumber: ByteTrack: Multi-Object Tracking by Associating Every Detection Box |
| 35 | docs/DRAFT/2-tinjauan-pustaka.tex:316 | pada lingkungan dinamis \cite{zhang2022bytetrack_eccv}. | zhang2022bytetrack_eccv | ya | reachable | terpetakan-bibliografis | Judul sumber: ByteTrack: Multi-Object Tracking by Associating Every Detection Box |
| 36 | docs/DRAFT/2-tinjauan-pustaka.tex:321 | \caption{Pipeline ByteTrack \cite{zhang2022bytetrack_eccv}. Arsitektur ini mengintegrasikan tahap deteksi dan asosiasi secara bertingkat untuk mempertahankan identitas objek pada video \textit{real-time}.} | zhang2022bytetrack_eccv | ya | reachable | terpetakan-bibliografis | Judul sumber: ByteTrack: Multi-Object Tracking by Associating Every Detection Box |
| 37 | docs/DRAFT/2-tinjauan-pustaka.tex:345 | \caption{Ilustrasi proses asosiasi dua tahap pada ByteTrack. Tahap pertama mengasosiasikan deteksi skor tinggi, kemudian tahap kedua memulihkan identitas objek melalui asosiasi dengan deteksi skor rendah \cite{zhang2022b... | zhang2022bytetrack_eccv | ya | reachable | terpetakan-bibliografis | Judul sumber: ByteTrack: Multi-Object Tracking by Associating Every Detection Box |
| 38 | docs/DRAFT/2-tinjauan-pustaka.tex:355 | dan analisis historis \cite{vyas2025demystifying}. Struktur ini memungkinkan | vyas2025demystifying | ya | reachable | terpetakan-bibliografis | Judul sumber: Demystifying Dimensional Modeling for Modern Data Warehousing |
| 39 | docs/DRAFT/2-tinjauan-pustaka.tex:362 | skalabilitas serta efisiensi analitik \cite{golfarelli2024bigdata}. | golfarelli2024bigdata | ya | reachable | terpetakan-bibliografis | Judul sumber: From Star Schemas to Big Data: 20 Years of Data Warehouse Research |
| 40 | docs/DRAFT/2-tinjauan-pustaka.tex:394 | \cite{bhatt2024grafana}. Melalui antarmuka web, Grafana membantu pengguna | bhatt2024grafana | ya | dead | terpetakan-bibliografis | Judul sumber: Leveraging Grafana for Real-Time Data Visualization in Cloud-Native Environments |
| 41 | docs/DRAFT/2-tinjauan-pustaka.tex:405 | \textit{batch} \cite{patel2025streaming}. | patel2025streaming | ya | unverifiable | terpetakan-bibliografis | Judul sumber: Integrating Stream Processing with Data Warehouses for Real-Time Analytics |
| 42 | docs/DRAFT/2-tinjauan-pustaka.tex:411 | mengikuti protokol \textit{MS COCO} \cite{lin2014microsoft} dengan metrik | lin2014microsoft | ya | reachable | terpetakan-bibliografis | Judul sumber: Microsoft COCO: Common Objects in Context |
| 43 | docs/DRAFT/2-tinjauan-pustaka.tex:434 | \caption{Ilustrasi kategori hasil deteksi objek pada sistem \textit{object detection}: True Positive (TP), False Positive (FP), dan False Negative (FN) \cite{false_positive_2013}.} | false_positive_2013 | ya | restricted | terpetakan-bibliografis | Judul sumber: Object Detection Using SURF and Superpixels |
| 44 | docs/DRAFT/2-tinjauan-pustaka.tex:466 | \caption{Hubungan antara \textit{Precision}, \textit{Recall}, dan \textit{Intersection over Union} (IoU) pada sistem deteksi objek. Nilai IoU dihitung dari area tumpang tindih antara kotak prediksi dan anotasi \textit{gr... | labelyourdata2024metrics | ya | dead | terpetakan-bibliografis | Judul sumber: Object Detection Metrics: Precision, Recall, mAP, and More |
| 45 | docs/DRAFT/2-tinjauan-pustaka.tex:475 | \cite{lin2014microsoft}. Kedua metrik ini menilai keseimbangan antara | lin2014microsoft | ya | reachable | terpetakan-bibliografis | Judul sumber: Microsoft COCO: Common Objects in Context |
| 46 | docs/DRAFT/2-tinjauan-pustaka.tex:524 | \cite{kreps2014questioning}. Dua metrik utama yang digunakan adalah | kreps2014questioning | ya | restricted | terpetakan-bibliografis | Judul sumber: Questioning the Lambda Architecture |
| 47 | docs/DRAFT/2-tinjauan-pustaka.tex:527 | \cite{kleppmann2017designing}. \textit{Throughput} menunjukkan jumlah unit | kleppmann2017designing | ya | reachable | terpetakan-bibliografis | Judul sumber: Designing Data-Intensive Applications: The Big Ideas Behind Reliable, Scalable, and Maintainable Systems |
| 48 | docs/DRAFT/2-tinjauan-pustaka.tex:530 | (FPS) \cite{marz2015big}. | marz2015big | ya | reachable | terpetakan-bibliografis | Judul sumber: Big Data: Principles and Best Practices of Scalable Real-Time Data Systems |
| 49 | docs/DRAFT/2-tinjauan-pustaka.tex:533 | dikeluarkan \cite{kleppmann2017designing}. Pada arsitektur Kappa, seluruh | kleppmann2017designing | ya | reachable | terpetakan-bibliografis | Judul sumber: Designing Data-Intensive Applications: The Big Ideas Behind Reliable, Scalable, and Maintainable Systems |
| 50 | docs/DRAFT/2-tinjauan-pustaka.tex:540 | deteksi pelanggaran lalu lintas \cite{kreps2014questioning}. | kreps2014questioning | ya | restricted | terpetakan-bibliografis | Judul sumber: Questioning the Lambda Architecture |
| 51 | docs/DRAFT/3-metodologi-penelitian.tex:71 | Sistem dibangun menggunakan \textit{Kappa Architecture} \cite{kreps2014questioning}. Pendekatan ini menempatkan pemrosesan aliran data sebagai jalur utama untuk data waktu nyata dan historis sehingga kompleksitas operasi... | kreps2014questioning | ya | restricted | terpetakan-bibliografis | Judul sumber: Questioning the Lambda Architecture |
| 52 | docs/DRAFT/3-metodologi-penelitian.tex:112 | Sistem mengintegrasikan model deteksi objek YOLOv8 dan algoritma pelacakan multiobjek ByteTrack untuk mengidentifikasi pengendara yang menggunakan dan tidak menggunakan helm. Integrasi ini menjaga akurasi pelacakan pada ... | zhang2022bytetrack_eccv | ya | reachable | terpetakan-bibliografis | Judul sumber: ByteTrack: Multi-Object Tracking by Associating Every Detection Box |
| 53 | docs/DRAFT/4-hasil-pembahasan.tex:37 | Berdasarkan Tabel~\ref{tab:distribusi-objek}, proporsi antarobjek relatif seimbang. Objek \texttt{MOTORCYCLE} menjadi objek terbanyak (921 anotasi), diikuti oleh \texttt{DRIVER\_HELMET} (730 anotasi) dan \texttt{DRIVER\_... | oksuz2020imbalance | ya | reachable | terpetakan-bibliografis | Judul sumber: Imbalance Problems in Object Detection: A Review |
| 54 | docs/DRAFT/4-hasil-pembahasan.tex:67 | Berdasarkan Gambar~\ref{fig:augmentasi-visual}, setiap transformasi geometris dan fotometrik memberikan kontribusi spesifik terhadap ketahanan model. Transformasi spasial berupa rotasi ($-8^\circ$ hingga $+8^\circ$) dan ... | amin2022traffic | ya | restricted | terpetakan-bibliografis | Judul sumber: Traffic Management: Multi-Scale Vehicle Detection in Varying Weather Conditions Using YOLOv4 and Spatial Pyramid Pooling |
| 55 | docs/DRAFT/4-hasil-pembahasan.tex:78 | Pada fase pertengahan (\textit{epoch} 50--150), kurva validasi mengalami fluktuasi dan beberapa lonjakan. Kondisi ini menunjukkan bahwa kemampuan generalisasi spasial belum sepenuhnya stabil. Ketika sensitivitas deteksi ... | zheng2023improved | ya | restricted | terpetakan-bibliografis | Judul sumber: An Improved YOLOv8 Model for Traffic Object Detection in Complex Scenarios |
| 56 | docs/DRAFT/4-hasil-pembahasan.tex:116 | Nilai \textit{Mean Average Precision} (mAP@50) sebesar 91,4\% sejalan dengan temuan Doria Usta dkk. (2025) yang menyatakan bahwa YOLOv8 memiliki kemampuan ekstraksi fitur spasial yang kuat untuk pemantauan lalu lintas pa... | doriausta2025intelligent | ya | restricted | terpetakan-bibliografis | Judul sumber: Intelligent Traffic Management: Comparative Evaluation of YOLOv3, YOLOv5, and YOLOv8 for Vehicle Detection in Urban Envi |
| 57 | docs/DRAFT/4-hasil-pembahasan.tex:138 | Berdasarkan Tabel~\ref{tab:metrik-test-objek}, terlihat variasi kinerja yang mencerminkan perbedaan kompleksitas fitur visual antarobjek. Objek \texttt{MOTORCYCLE} mencatat AP tertinggi, yaitu 94,0\%. Capaian ini wajar k... | alghamdi2023vehicle | ya | restricted | terpetakan-bibliografis | Judul sumber: Vehicle Detection and Recognition Approach in Multi-Scale Traffic Monitoring System via Graph-Based Data Optimization |
| 58 | docs/DRAFT/4-hasil-pembahasan.tex:260 | Analisis pada Tabel~\ref{tab:output-yolo} menunjukkan efisiensi komputasi yang tinggi pada arsitektur pendeteksi satu tahap. Transformasi dari piksel menjadi larik parameter numerik menunjukkan reduksi ukuran data yang s... | redmon2016you | ya | reachable | terpetakan-bibliografis | Judul sumber: You Only Look Once: Unified, Real-Time Object Detection |
| 59 | docs/DRAFT/4-hasil-pembahasan.tex:411 | Hasil menunjukkan bahwa sistem pelacakan dapat mencatat 134 objek unik dan tetap stabil saat kepadatan mencapai 11 objek dalam satu \textit{frame} (Tabel~\ref{tab:bytetrack-basic-stats}). Temuan ini menunjukkan bahwa Byt... | jocher2023ultralytics | ya | reachable | terpetakan-bibliografis | Judul sumber: Ultralytics YOLO |
| 60 | docs/DRAFT/4-hasil-pembahasan.tex:510 | Berdasarkan Tabel~\ref{tab:latency-decomposition}, komponen yang paling banyak menggunakan waktu proses adalah inferensi YOLOv8 (96,8\%), sehingga menjadi titik hambatan utama. Sebaliknya, proses pelacakan ByteTrack dan ... | zhang2022bytetrack | ya | reachable | terpetakan-bibliografis | Judul sumber: {ByteTrack}: Multi-Object Tracking by Associating Every Detection Box |

## Rencana Perbaikan Aman
1. Merge kandidat high-confidence: liu2025vehicle, liu2025vehicleflow (same DOI 10.3390/wevj16010013).
2. Merge kandidat high-confidence: zhang2022bytetrack_eccv, zhang2022bytetrack_full (same DOI 10.1007/978-3-031-20047-2_1).
3. Koreksi metadata DOI: ubah dendorfer2021motchallenge ke DOI 10.1007/s11263-020-01393-0; jangan merge dengan luiten2021hota.
4. Merge kandidat high-confidence: kimball2013dwtoolkit, kimball2013toolkit (same normalized title+year+first-author).
5. Hapus field month kosong pada key itera2024revisirenstra
6. Hapus field month kosong pada key muryatma2022analisis
7. Validasi dan ganti URL/DOI mati untuk key aboah2023helmet dengan tautan penerbit/DOI canonical
8. Validasi dan ganti URL/DOI mati untuk key bernardin2008evaluating dengan tautan penerbit/DOI canonical
9. Validasi dan ganti URL/DOI mati untuk key bhatt2024grafana dengan tautan penerbit/DOI canonical
10. Validasi dan ganti URL/DOI mati untuk key feick2018fundamentals dengan tautan penerbit/DOI canonical
11. Validasi dan ganti URL/DOI mati untuk key itera2020disiplin dengan tautan penerbit/DOI canonical
12. Validasi dan ganti URL/DOI mati untuk key kirmani2017dimensional dengan tautan penerbit/DOI canonical
13. Validasi dan ganti URL/DOI mati untuk key labelyourdata2024metrics dengan tautan penerbit/DOI canonical
14. Validasi dan ganti URL/DOI mati untuk key liu2020scalable dengan tautan penerbit/DOI canonical
15. Validasi dan ganti URL/DOI mati untuk key rektoritrea2017disiplin dengan tautan penerbit/DOI canonical
16. Validasi dan ganti URL/DOI mati untuk key samrat2023kappa dengan tautan penerbit/DOI canonical
17. Validasi dan ganti URL/DOI mati untuk key saputra2021pelaksanaan dengan tautan penerbit/DOI canonical
18. Validasi dan ganti URL/DOI mati untuk key spark2024guide dengan tautan penerbit/DOI canonical
19. Re-check konektivitas untuk key alfaridzi2025analisis; tandai sementara sebagai unverifiable
20. Re-check konektivitas untuk key patel2025streaming; tandai sementara sebagai unverifiable
21. Re-check konektivitas untuk key radarlampung2025brt; tandai sementara sebagai unverifiable
22. Re-check konektivitas untuk key ramirez2025observability; tandai sementara sebagai unverifiable
23. Re-check konektivitas untuk key ui2017peraturan; tandai sementara sebagai unverifiable

## Catatan
- Pemetaan semua kalimat bercite dilakukan pada level key sitasi dan metadata sumber.
- Verifikasi isi kutipan per halaman (full-text evidence) perlu tahap lanjutan berbasis MCP paper-search per key prioritas.