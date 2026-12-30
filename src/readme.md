### LibTopoART

[LibTopoART](https://www.libtopoart.eu) provides platform-independent C# implementations of several neural networks based on the TopoART architecture. This architecture has been developed as a unified machine learning approach tackling frequent problems arising in cognitive robotics and advanced machine learning, such as online-learning, lifelong learning from data streams, as well as incremental learning and prediction from non-stationary data, noisy data, imbalanced data, and incomplete data.

TopoART combines elements of Adaptive Resonance Theory (ART) and topology-learning neural networks. From ART, it inherits fast learning, resistance to catastrophic forgetting, and an incremental architecture allowing for the insertion of new neurons on demand. By additionally associating related neurons, TopoART represents the topology of its input. Therefore, clusters of arbitrary shapes can be learnt, the spatio-temporal context of input can be used to facilitate network training, and episodes can be formed. Moreover, TopoART enables stable online clustering of stationary and non-stationary data at multiple levels of detail in parallel.

Besides the TopoART neural network itself, LibTopoART comprises implementations of Episodic TopoART (episodic clustering of data streams), Hypersphere TopoART (clustering and topology-learning), TopoART-AM (associative memory), TopoART-C and Hypersphere TopoART-C (classification), and TopoART-R (regression).

The computations of these neural networks are performed using the C# data type decimal, which is a base-10 type providing a higher precision than float and double. For most networks, accelerated variants exist which internally use fixed-point arithmetic to reduce the computation time.

The reference manual, samples, and visualisation tools can be downloaded from the [LibTopoART website](https://www.libtopoart.eu/release_notes_v110.php).

If you use LibTopoART for scientific purposes, please cite the following paper:

Marko Tscherepanow (2010). TopoART: A topology learning hierarchical ART network. In *Proceedings of the International Conference on Artificial Neural Networks (ICANN)*, LNCS 6354, pp. 157–167. Berlin, Germany: Springer.
