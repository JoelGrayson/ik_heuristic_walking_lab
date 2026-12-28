"""Heuristic walking - a trotting gait on all four legs (handout Parts 4-5).

Run the controller stack first (separate terminal):
    ros2 launch walking.launch.py
Then run this node:
    python3 walking.py

All twelve joints are commanded here (see walking.yaml). FK and IK for all four
legs come from kinematics.py.

Building the joint cache runs your gradient-descent IK 200 times and takes a few
seconds. Once your gait is working you can save and reuse it:

    python3 walking.py --save-cache   # compute, then write the cache to disk
    python3 walking.py --use-cache    # skip the solve and load it back

Rebuild the cache (plain run, or --save-cache) any time you change the keyframes.
"""

WALK_BACKWARDS = False

import argparse
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import numpy as np

from kinematics import LEG_FK, inverse_kinematics

np.set_printoptions(precision=3, suppress=True)

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'joint_positions_cache.npz')


class InverseKinematics(Node):

    def __init__(self, use_cache=False, save_cache=False):
        super().__init__('inverse_kinematics')
        self.joint_subscription = self.create_subscription(
            JointState,
            'joint_states',
            self.listener_callback,
            10)
        self.joint_subscription  # prevent unused variable warning

        self.command_publisher = self.create_publisher(
            Float64MultiArray,
            '/forward_command_controller/commands',
            10
        )

        self.joint_positions = None
        self.joint_velocities = None
        self.target_joint_positions = None
        self.counter = 0

        # Keyframes of a single leg's cycle, in the leg's own frame. The per-leg
        # offsets below place them under the correct hip.
        # # Default
        liftoff_position = np.array([-0.05, 0.0, -0.14])
        mid_swing_position = np.array([0.0, 0.0, -0.05])
        touch_down_position = np.array([0.05, 0.0, -0.14])
        stand_position_1 = np.array([0.025, 0.0, -0.14])
        stand_position_2 = np.array([0.0, 0.0, -0.14])
        stand_position_3 = np.array([-0.025, 0.0, -0.14])

        # # Fast - doesn't work
        # liftoff_position = np.array([-0.08, 0.0, -0.14])
        # mid_swing_position = np.array([0.0, 0.0, -0.05])
        # touch_down_position = np.array([0.08, 0.0, -0.14])
        # stand_position_1 = np.array([0.04, 0.0, -0.14])
        # stand_position_2 = np.array([0.0, 0.0, -0.14])
        # stand_position_3 = np.array([-0.08, 0.0, -0.14])

        # Slow
        # liftoff_position = np.array([-0.02, 0.0, -0.14])
        # mid_swing_position = np.array([0.0, 0.0, -0.05])
        # touch_down_position = np.array([0.02, 0.0, -0.14])
        # stand_position_1 = np.array([0.01, 0.0, -0.14])
        # stand_position_2 = np.array([0.0, 0.0, -0.14])
        # stand_position_3 = np.array([-0.01, 0.0, -0.14])


        ## trotting
        # TODO 7: Implement each leg's trajectory in the trotting gait.
        rf_ee_offset = np.array([0.06, -0.09, 0])
        rf_ee_triangle_positions = np.array([
            ################################################################################################
            # TODO 7: Implement the trotting gait
            ################################################################################################
            liftoff_position,
            mid_swing_position,
            touch_down_position,
            stand_position_1,
            stand_position_2,
            stand_position_3
        ]) + rf_ee_offset

        lf_ee_offset = np.array([0.06, 0.09, 0])
        lf_ee_triangle_positions = np.array([
            ################################################################################################
            # TODO 7: Implement the trotting gait
            ################################################################################################
            stand_position_1,
            stand_position_2,
            stand_position_3,
            liftoff_position,
            mid_swing_position,
            touch_down_position
        ]) + lf_ee_offset

        rb_ee_offset = np.array([-0.11, -0.09, 0])
        rb_ee_triangle_positions = np.array([
            ################################################################################################
            # TODO 7: Implement the trotting gait
            ################################################################################################
            stand_position_1,
            stand_position_2,
            stand_position_3,
            liftoff_position,
            mid_swing_position,
            touch_down_position
        ]) + rb_ee_offset

        lb_ee_offset = np.array([-0.11, 0.09, 0])
        lb_ee_triangle_positions = np.array([
            ################################################################################################
            # TODO 7: Implement the trotting gait
            ################################################################################################
            liftoff_position,
            mid_swing_position,
            touch_down_position,
            stand_position_1,
            stand_position_2,
            stand_position_3
        ]) + lb_ee_offset

        ## walking - rotates fl, br, fr, bl. 3 on ground at a time.
        # 3 to raise/put back down
        # 3*3 for standing still
        walking_liftoff_position = np.array([-0.05, 0.0, -0.14])
        walking_mid_swing_position = np.array([0.0, 0.0, -0.05])
        walking_touch_down_position = np.array([0.05, 0.0, -0.14])
        walking_stand_position_1 = np.array([0.04, 0.0, -0.14])
        walking_stand_position_2 = np.array([0.03, 0.0, -0.14])
        walking_stand_position_3 = np.array([0.02, 0.0, -0.14])
        walking_stand_position_4 = np.array([0.01, 0.0, -0.14])
        walking_stand_position_5 = np.array([0.00, 0.0, -0.14])
        walking_stand_position_6 = np.array([-0.01, 0.0, -0.14])
        walking_stand_position_7 = np.array([-0.02, 0.0, -0.14])
        walking_stand_position_8 = np.array([-0.03, 0.0, -0.14])
        walking_stand_position_9 = np.array([-0.04, 0.0, -0.14])

        rf_ee_offset = np.array([ 0.075, -0.09, 0])
        lf_ee_offset = np.array([ 0.075,  0.09, 0])
        rb_ee_offset = np.array([-0.075, -0.09, 0])
        lb_ee_offset = np.array([-0.075,  0.09, 0])

        lf_ee_triangle_positions = np.array([
            walking_liftoff_position,
            walking_mid_swing_position,
            walking_touch_down_position,
            walking_stand_position_1,
            walking_stand_position_2,
            walking_stand_position_3,
            walking_stand_position_4,
            walking_stand_position_5,
            walking_stand_position_6,
            walking_stand_position_7,
            walking_stand_position_8,
            walking_stand_position_9,
        ]) + lf_ee_offset

        rb_ee_triangle_positions = np.array([
            walking_stand_position_7,
            walking_stand_position_8,
            walking_stand_position_9,
            walking_liftoff_position,
            walking_mid_swing_position,
            walking_touch_down_position,
            walking_stand_position_1,
            walking_stand_position_2,
            walking_stand_position_3,
            walking_stand_position_4,
            walking_stand_position_5,
            walking_stand_position_6,
        ]) + rb_ee_offset

        rf_ee_triangle_positions = np.array([
            walking_stand_position_4,
            walking_stand_position_5,
            walking_stand_position_6,
            walking_stand_position_7,
            walking_stand_position_8,
            walking_stand_position_9,
            walking_liftoff_position,
            walking_mid_swing_position,
            walking_touch_down_position,
            walking_stand_position_1,
            walking_stand_position_2,
            walking_stand_position_3,
        ]) + rf_ee_offset

        lb_ee_triangle_positions = np.array([
            walking_stand_position_1,
            walking_stand_position_2,
            walking_stand_position_3,
            walking_stand_position_4,
            walking_stand_position_5,
            walking_stand_position_6,
            walking_stand_position_7,
            walking_stand_position_8,
            walking_stand_position_9,
            walking_liftoff_position,
            walking_mid_swing_position,
            walking_touch_down_position,
        ]) + lb_ee_offset

        self.ee_triangle_positions = [rf_ee_triangle_positions, lf_ee_triangle_positions, rb_ee_triangle_positions, lb_ee_triangle_positions]
        self.fk_functions = LEG_FK

        if use_cache:
            self.target_joint_positions_cache, self.target_ee_cache = self.load_cached_joint_positions()
        else:
            self.target_joint_positions_cache, self.target_ee_cache = self.cache_target_joint_positions()
            if save_cache:
                self.save_cached_joint_positions()
        print(f'shape of target_joint_positions_cache: {self.target_joint_positions_cache.shape}')
        print(f'shape of target_ee_cache: {self.target_ee_cache.shape}')

        self.pd_timer_period = 1.0 / 200  # 200 Hz
        self.ik_timer_period = 1.0 / 100  # 100 Hz
        self.pd_timer = self.create_timer(self.pd_timer_period, self.pd_timer_callback)
        self.ik_timer = self.create_timer(self.ik_timer_period, self.ik_timer_callback)

    def forward_kinematics(self, theta):
        return np.concatenate([self.fk_functions[i](theta[3*i: 3*i+3]) for i in range(4)])

    def listener_callback(self, msg):
        joints_of_interest = [
            'leg_front_r_1', 'leg_front_r_2', 'leg_front_r_3',
            'leg_front_l_1', 'leg_front_l_2', 'leg_front_l_3',
            'leg_back_r_1', 'leg_back_r_2', 'leg_back_r_3',
            'leg_back_l_1', 'leg_back_l_2', 'leg_back_l_3'
        ]
        self.joint_positions = np.array([msg.position[msg.name.index(joint)] for joint in joints_of_interest])
        self.joint_velocities = np.array([msg.velocity[msg.name.index(joint)] for joint in joints_of_interest])

    def interpolate_triangle(self, t, leg_index):
        ################################################################################################
        # TODO 8: implement interpolation for all 4 legs here
        # Unlike in ik.py, t is a float between 0 and 1 covering one full gait cycle, and each leg has
        # six keyframes instead of three.
        ################################################################################################

        # Scale t from 0 to num_positions - 1
        num_positions = len(self.ee_triangle_positions[0])
        t *= num_positions
        t %= num_positions

        decimal = t % 1
        t = int(t) #0 to num_positions - 1
        v = self.ee_triangle_positions[leg_index] #vector of points
        
        a = v[t]
        b = v[(t + 1) % num_positions] #wraps around so num_positions paired with 0
        return (1 - decimal) * a + decimal * b
        

    def cache_target_joint_positions(self):
        # Calculate and store the target joint positions for a cycle and all 4 legs
        target_joint_positions_cache = []
        target_ee_cache = []
        for leg_index in range(4):
            target_joint_positions_cache.append([])
            target_ee_cache.append([])
            target_joint_positions = [0] * 3
            for t in np.arange(0, 1, 0.02):
                print(f'Leg {leg_index}, t={t:.2f}')
                target_ee = self.interpolate_triangle(t, leg_index)
                # The cache is solved once at startup, so it can afford a tighter
                # tolerance than ik.py's live solve.
                target_joint_positions = inverse_kinematics(
                    self.fk_functions[leg_index], target_ee, target_joint_positions,
                    max_iterations=100, tolerance=1e-4)

                target_joint_positions_cache[leg_index].append(target_joint_positions)
                target_ee_cache[leg_index].append(target_ee)

        # (4, 50, 3) -> (50, 12)
        target_joint_positions_cache = np.concatenate(target_joint_positions_cache, axis=1)
        target_ee_cache = np.concatenate(target_ee_cache, axis=1)

        return target_joint_positions_cache, target_ee_cache

    def save_cached_joint_positions(self):
        np.savez(CACHE_FILE,
                 target_joint_positions=self.target_joint_positions_cache,
                 target_ee=self.target_ee_cache)
        print(f'Saved joint position cache to {CACHE_FILE}')

    def load_cached_joint_positions(self):
        # Load a previously saved cache. Regenerate it whenever you change the keyframes!
        try:
            data = np.load(CACHE_FILE)
        except FileNotFoundError:
            print(f'No cache at {CACHE_FILE}. Run with --save-cache once to create it.')
            raise
        print(f'Loaded cached joint positions from {CACHE_FILE}')
        return data['target_joint_positions'], data['target_ee']

    def get_target_joint_positions(self):
        target_joint_positions = self.target_joint_positions_cache[self.counter]
        target_ee = self.target_ee_cache[self.counter]
        
        if WALK_BACKWARDS:
            self.counter -= 1
            if self.counter <= 0:
                self.counter = self.target_joint_positions_cache.shape[0] - 1
        else:
            self.counter += 1
            if self.counter >= self.target_joint_positions_cache.shape[0]:
                self.counter = 0

        return target_ee, target_joint_positions

    def ik_timer_callback(self):
        if self.joint_positions is not None:
            target_ee, self.target_joint_positions = self.get_target_joint_positions()
            current_ee = self.forward_kinematics(self.joint_positions)

            self.get_logger().info(
                f'Target EE: {target_ee}, \
                Current EE: {current_ee}, \
                Target Angles: {self.target_joint_positions}, \
                Target Angles to EE: {self.forward_kinematics(self.target_joint_positions)}, \
                Current Angles: {self.joint_positions}')

    def pd_timer_callback(self):
        if self.target_joint_positions is not None:
            command_msg = Float64MultiArray()
            command_msg.data = self.target_joint_positions.tolist()
            self.command_publisher.publish(command_msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--use-cache', action='store_true',
                        help='load the joint cache from disk instead of solving IK')
    parser.add_argument('--save-cache', action='store_true',
                        help='solve IK, then save the joint cache to disk')
    args, _ = parser.parse_known_args()

    rclpy.init()
    inverse_kinematics = InverseKinematics(use_cache=args.use_cache, save_cache=args.save_cache)

    try:
        rclpy.spin(inverse_kinematics)
    except KeyboardInterrupt:
        print("Program terminated by user")
    finally:
        # Send zero torques
        zero_torques = Float64MultiArray()
        zero_torques.data = [0.0] * 12
        inverse_kinematics.command_publisher.publish(zero_torques)

        inverse_kinematics.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
