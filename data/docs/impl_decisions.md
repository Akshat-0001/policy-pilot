# Implementation Decisions Log - Northwind Mutual Policy Platform

## D-014 No claim bonus storage

The NCB is stored as a policy-level attribute, not on the driver record, because the insurer transfers NCB with the vehicle owner and not with named drivers.

## D-021 GST calculation

GST at 18% is calculated in the billing module, not in the rating engine. Rating returns premium before tax so that the same rating results can be reused for quotes in other states.

## D-027 Claims portal integration

The customer portal sends new claims to the claims system as a REST event named claim.created. The claims system replies with the claim number within 5 seconds or the portal shows a pending reference.

## D-033 Free-look period

The 15-day free-look period for MPC01 is configured as a product rule rather than hard-coded, so that it can be changed per state if regulation differs.

## D-038 Home contents launch

HCT01 will go live only after the policy schedule wording is signed off by legal. Until then it stays in the UAT environment.
