# Introduction

Networks are everywhere. The most familiar example is a family or extended family, where people are connected by blood ties. People also form friendships, which are another kind of network. We see networks in the roads that connect cities, in the electrical wires that bring power to our homes, and within our own bodies — where neurons form the intricate “neural network” of the brain. On a global scale, computers form vast networks, including the World Wide Web. And in the economy, firms are also embedded in networks. These can be simple business-to-business relationships, where firms compete in the same market, or input–output relations, where the output of one firm becomes the input of another.

Across all these examples, a network can be thought of as two or more entities that are interconnected.

Scientists and economists have long been fascinated by networks. They have devoted countless hours to studying how networks form, what their key properties are, and how they evolve. Economists in particular are interested in how the network surrounding a firm or individual shapes its outcomes.

A typical economic question might be: if a supplier suffers a shock, what happens to all the buyers that depend on them? Can they quickly find new suppliers? How do such shocks ripple through the economy, affecting prices and quantities? These are not just abstract questions — think of the recent CrowdStrike outage, which brought down millions of Windows systems and caused hundreds of billions in losses worldwide.

To answer questions about how shocks propagate, we need a detailed understanding of networks. But unlike road networks or computer networks, data on inter-firm networks are extremely scarce. In economics, the standard dataset is panel data: repeated observations of individual firms over time. Such data typically do not reveal who transacts with whom. To address this gap, economists usually rely on two approaches:

1. **Linking panel data with tax records.** Tax data often contain detailed buyer–supplier relationships. The drawback is that these records are highly sensitive, so only a handful of researchers (often within central banks or government agencies) can access them.
2. **Using industry-level input–output tables.** By aggregating firms into industries, we can infer flows of inputs and outputs across sectors. This reveals the network structure at the industry level, but it cannot answer firm-level questions.

A recent paper takes a different approach: using data from the electrical grid. Because power stations are physically connected, a shock to one station often affects others. By studying correlations in power flows, the authors were able to recover the structure of the grid itself.

Inspired by this idea, I propose a new way to estimate inter-firm input–output networks. The intuition is simple: if we observe the prices that suppliers charge and the prices that buyers pay, we can detect correlations that reveal the underlying network. The key assumption is that in the short run, firms do not rapidly switch suppliers after a shock. This “stickiness” allows us to infer connections.

To illustrate this method, I will simulate a simple economy with an embedded network. I will first describe in detail how the simulation works, and then show how to recover the network from the simulated data.
