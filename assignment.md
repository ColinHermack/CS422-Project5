# Assignment 5: Collective Communication

CS 422: Computer Networks, Fall 2026
Instructor: Vamsi Addanki
TAs: Youngsuk Kim, Xiao Luo, and Albert Vo

**Due Date: Dec 02, 2026 @ 11:45 PM Eastern Time**

## AllReduce

Implement the following algorithms using pytorch gloo backend with isend, irecv and wait functions (or using MPI directly as a C program with corresponding functions for send and recv). Test the algorithms across varying number of processes/ranks, and message sizes.

- AllGather: Ring, Recursive doubling (halving/doubling), and Swing.
- Broadcast: Binary tree, and Binomial tree
- Do one plot for AllGather, and one for Broadcast, with x-axis as message sizes (pick a range e.g., 1KB to 64MB), and y-axis as the completion time. Do the same for a fixed message size, and varying number of processes/ranks on x-axis. As the message size grows, the experiment may consume more system memory. It is acceptable to limit the message size. Increase the number of ranks at least until 8. A higher number of ranks is better to visualize the trend, but lower number of ranks is acceptable if you are limited by CPU resource.
- **Bonus:** Connect machines in a ring topology. Make sure to disconnect the machines from any external network. Setup the LAN, IP addresses, routing etc., such that all machines are able to ping each other, and have ssh access to each other. Now, run the same experiments as above. The setup involves one 5-port switch, and each student's machine connects to the switch using an ethernet cable. The ring must be enforced by configuring the routing tables and ARP on each machine. Consider 5 machines labelled as n₁ to n₅. So, a path n₁ → n₃ in a ring means: n₁ sends data to the switch, the switch sends it back to n₂, then n₂ performs routing and sends to the switch, and the switch sends it back to n₃. You can use tools like `tcpdump` to verify the path taken by the packets. Note that the switch is a layer-2 unmanaged switch and cannot be configured separately. The switch only learns MAC address association on each of its ports.

  Document the configurations that enforce ring, how you verify that ring is enforced, and the results of the experiments in the report. You need to demonstrate a functional routing setup, along with at least one run in-person in order to get the bonus.

  We can offer one 5-port switch, and 5 ethernet cables (RJ45) to each group. **Please form groups of 5 students for this assignment if you are choosing the bonus option.** If you need this equipment, please email the TAs with the subject line: `Request for Switch and Cables for Assignment 5`, and include the names of all group members in the email. We will arrange for you to pick up the equipment on November 24. **Deadline to inform us:** November 21.

## Report

Include a GitHub or GitLab repository link, with links to the relevant functions or line ranges. Brightspace submission should be a single PDF.

**Note:** Grading for the bonus part will be entirely based on in-person demonstration during the week of December 07.

**Grace period:** 3 days (72 Hours) grace period is allowed for submission. After the grace period, 25% off for every 24 hours late, rounded up.
